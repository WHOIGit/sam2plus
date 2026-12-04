"""Tests for Segmenter runtime: fake-predictor CPU tests, lazy torch error, and optional GPU test (Tasks 6.1-6.3)."""

from __future__ import annotations

import hashlib
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from sam2plus.options import MarginMode, PostprocessOptions, SegmentOptions, SubpatchingOptions
from sam2plus.schemas import OutcomeStatus, Prompt, SegmentRequest
from sam2plus.segmenter import DebugArtifact, Segmenter, compute_file_sha256


class FakePredictor:
    """Deterministic CPU predictor recording set_image and predict calls."""

    def __init__(self, *, score: float = 0.92, empty_on_box_width: int | None = None) -> None:
        self.set_image_shapes: list[tuple[int, int, int]] = []
        self.predict_calls: list[dict] = []
        self._current_shape: tuple[int, int] = (0, 0)
        self._score = score
        self._empty_on_box_width = empty_on_box_width

    def set_image(self, image: np.ndarray) -> None:
        self.set_image_shapes.append(tuple(image.shape))
        self._current_shape = (int(image.shape[0]), int(image.shape[1]))

    def predict(
        self,
        point_coords=None,
        point_labels=None,
        box=None,
        multimask_output: bool = True,
    ):
        self.predict_calls.append(
            {
                "point_coords": point_coords,
                "point_labels": point_labels,
                "box": box,
                "multimask_output": multimask_output,
            }
        )
        h, w = self._current_shape
        mask = np.zeros((1, h, w), dtype=np.bool_)
        is_empty = (
            box is not None
            and self._empty_on_box_width is not None
            and int(round(box[2] - box[0])) == self._empty_on_box_width
        )
        if not is_empty:
            if box is not None:
                x1, y1, x2, y2 = [int(round(v)) for v in box]
                x1, x2 = max(0, x1), min(w, x2)
                y1, y2 = max(0, y1), min(h, y2)
                if x2 > x1 and y2 > y1:
                    mask[0, y1:y2, x1:x2] = True
            elif point_coords is not None and len(point_coords) > 0:
                px, py = int(round(point_coords[0][0])), int(round(point_coords[0][1]))
                y1, y2 = max(0, py - 5), min(h, py + 5)
                x1, x2 = max(0, px - 5), min(w, px + 5)
                mask[0, y1:y2, x1:x2] = True
        scores = np.array([self._score], dtype=np.float32)
        logits = np.zeros((1, 1, 1), dtype=np.float32)
        return mask, scores, logits


@pytest.fixture
def fake_checkpoint(tmp_path: Path) -> tuple[Path, str]:
    p = tmp_path / "sam2.1_hiera_large.pt"
    data = b"fake-sam2-checkpoint-bytes"
    p.write_bytes(data)
    return p, hashlib.sha256(data).hexdigest()


# --- Task 6.1: missing extra, explicit inputs, SHA-256 verification ----------


def test_missing_model_extra_raises_clear_message(fake_checkpoint) -> None:
    ckpt, sha = fake_checkpoint
    code = f"""
import sys

class _BlockModelExtra:
    def find_spec(self, fullname, path, target=None):
        if fullname.split(".")[0] in {{"torch", "sam2"}}:
            raise ImportError(f"no {{fullname}}")
        return None

sys.meta_path.insert(0, _BlockModelExtra())

from sam2plus.segmenter import Segmenter

try:
    Segmenter("configs/sam2.1/sam2.1_hiera_l.yaml", {str(ckpt)!r}, device="cpu", expected_sha256={sha!r})
except ImportError as exc:
    assert "sam2plus[model]" in str(exc), str(exc)
else:
    raise AssertionError("expected ImportError")
"""
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert proc.returncode == 0, proc.stderr


def test_checkpoint_sha256_mismatch_fails_before_loading(fake_checkpoint) -> None:
    ckpt, sha = fake_checkpoint
    assert compute_file_sha256(ckpt) == sha
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        Segmenter(
            "configs/sam2.1/sam2.1_hiera_l.yaml",
            ckpt,
            device="cpu",
            expected_sha256="0" * 64,
        )


def test_two_segmenters_in_one_process_use_separate_checkpoints(tmp_path: Path) -> None:
    c1 = tmp_path / "m1.pt"
    c2 = tmp_path / "m2.pt"
    c1.write_bytes(b"one")
    c2.write_bytes(b"two")

    s1 = Segmenter("cfg1.yaml", c1, device="cpu", _predictor=FakePredictor(score=0.8))
    s2 = Segmenter("cfg2.yaml", c2, device="cpu", _predictor=FakePredictor(score=0.95))

    img = np.zeros((300, 300, 3), dtype=np.uint8)
    req = SegmentRequest(prompts=[Prompt(box=(20, 20, 60, 60))])
    r1 = s1.segment(img, req)
    r2 = s2.segment(img, req)
    assert r1.provenance.checkpoint_name == "m1.pt" and r1.outcomes[0].score == pytest.approx(0.8)
    assert r2.provenance.checkpoint_name == "m2.pt" and r2.outcomes[0].score == pytest.approx(0.95)
    assert r1.provenance.checkpoint_sha256 != r2.provenance.checkpoint_sha256


# --- Task 6.2: execution, window reuse, outcomes, debug hook, no files -------


def test_batch_outcomes_bad_prompt_empty_and_no_side_effects(fake_checkpoint, tmp_path: Path, monkeypatch) -> None:
    ckpt, sha = fake_checkpoint
    pred = FakePredictor(score=0.88, empty_on_box_width=75)
    seg = Segmenter(
        "configs/sam2.1/sam2.1_hiera_l.yaml",
        ckpt,
        device="cpu",
        expected_sha256=sha,
        _predictor=pred,
    )

    workdir = tmp_path / "clean_cwd"
    workdir.mkdir()
    monkeypatch.chdir(workdir)

    img = np.zeros((1500, 2000, 3), dtype=np.uint8)
    req = SegmentRequest(
        prompts=[
            Prompt(box=(900, 650, 1100, 850)),  # ok (width 200)
            Prompt(box=(2500, 10, 2600, 100)),  # failed: outside image
            Prompt(box=(100, 100, 175, 200)),   # empty (width 75)
            Prompt(box=(500, 500, 600, 600)),   # ok (width 100)
        ],
        options=SegmentOptions(
            subpatching=SubpatchingOptions(patch_size=1024),
            postprocess=PostprocessOptions(margin=0.1, margin_mode=MarginMode.MASK_HWAVG_FRACTION),
        ),
    )

    res = seg.segment(img, req)
    # No files written anywhere in cwd
    assert list(workdir.iterdir()) == []
    # Single-mask output enforced
    assert all(c["multimask_output"] is False for c in pred.predict_calls)

    assert [o.status for o in res.outcomes] == [
        OutcomeStatus.OK,
        OutcomeStatus.FAILED,
        OutcomeStatus.EMPTY,
        OutcomeStatus.OK,
    ]
    assert res.outcomes[0].mask is not None
    # 200x200 box -> 0.1 * 400 / 4 = 10 px margin -> bbox grows from (900,650,1100,850) by 10 on each side
    assert res.outcomes[0].resolved_margin_px == 10
    assert res.outcomes[0].mask.origin == (890, 640)
    assert res.outcomes[0].mask.shape == (220, 220)
    assert res.outcomes[0].window_offset == (488, 238)
    assert res.outcomes[0].used_subpatch is True

    assert res.outcomes[1].reason is not None and "outside" in res.outcomes[1].reason
    assert res.outcomes[2].mask is None and res.outcomes[2].score == pytest.approx(0.88)
    assert res.outcomes[3].mask is not None and res.outcomes[3].resolved_margin_px == 5

    # Repeat run yields identical results
    res2 = seg.segment(img, req)
    assert res == res2


def test_shared_window_reuses_set_image_and_records_fallback(fake_checkpoint) -> None:
    ckpt, _ = fake_checkpoint
    pred = FakePredictor()
    seg = Segmenter("cfg.yaml", ckpt, device="cpu", _predictor=pred)

    # 2000x1500 image: two prompts both need >1500px window -> both fall back to full frame
    img = np.zeros((1500, 2000, 3), dtype=np.uint8)
    req = SegmentRequest(
        prompts=[
            Prompt(box=(100, 100, 1600, 300)),
            Prompt(box=(100, 400, 1600, 600)),
        ],
        options=SegmentOptions(subpatching=SubpatchingOptions(patch_size=1024)),
    )
    res = seg.segment(img, req)
    assert len(pred.set_image_shapes) == 1  # shared full-frame embedding!
    assert pred.set_image_shapes[0] == (1500, 2000, 3)
    assert all(o.used_subpatch is False and o.status is OutcomeStatus.OK for o in res.outcomes)


def test_oversize_disallowed_fails_only_that_prompt(fake_checkpoint) -> None:
    ckpt, _ = fake_checkpoint
    seg = Segmenter("cfg.yaml", ckpt, device="cpu", _predictor=FakePredictor())
    img = np.zeros((1500, 2000, 3), dtype=np.uint8)
    req = SegmentRequest(
        prompts=[
            Prompt(box=(100, 100, 200, 200)),
            Prompt(box=(400, 200, 1600, 1400)),  # 1200x1200 > 1024
        ],
        options=SegmentOptions(subpatching=SubpatchingOptions(patch_size=1024, allow_oversize=False)),
    )
    res = seg.segment(img, req)
    assert res.outcomes[0].status is OutcomeStatus.OK
    assert res.outcomes[1].status is OutcomeStatus.FAILED
    assert "exceeds patch size" in (res.outcomes[1].reason or "")


def test_fullframe_resize_and_debug_hook(fake_checkpoint) -> None:
    ckpt, _ = fake_checkpoint
    pred = FakePredictor()
    seg = Segmenter("cfg.yaml", ckpt, device="cpu", _predictor=pred)

    img = np.zeros((300, 400, 3), dtype=np.uint8)
    req = SegmentRequest(
        prompts=[Prompt(box=(100, 80, 200, 180))],
        options=SegmentOptions(fullframe_resize=0.5, subpatching=None),
    )
    artifacts: list[DebugArtifact] = []
    res = seg.segment(img, req, debug_hook=artifacts.append)

    assert pred.set_image_shapes == [(150, 200, 3)]
    assert len(artifacts) == 1
    assert artifacts[0].window_image.shape == (150, 200, 3)
    assert artifacts[0].raw_mask.shape == (150, 200)
    # Returned mask is back at original 400x300 coordinates
    assert res.outcomes[0].mask is not None
    assert res.outcomes[0].mask.bbox == (100, 80, 200, 180)

    # Upscaling fails validation for that image
    bad_req = SegmentRequest(
        prompts=[Prompt(box=(10, 10, 50, 50))],
        options=SegmentOptions(fullframe_resize=(500, 500)),
    )
    with pytest.raises(ValueError, match="upscale"):
        seg.segment(img, bad_req)


# --- Task 6.3: real SAM2 GPU test (skips cleanly without CUDA + checkpoint) --


@pytest.mark.model
def test_real_sam2_model_on_cuda() -> None:
    ckpt_env = os.environ.get("SAM2_TEST_CHECKPOINT")
    if not ckpt_env or not Path(ckpt_env).is_file():
        pytest.skip("SAM2_TEST_CHECKPOINT not set to an existing checkpoint file")
    try:
        import torch
    except ImportError:
        pytest.skip("sam2plus[model] extra not installed")
    if not torch.cuda.is_available():
        pytest.skip("CUDA not available")

    seg = Segmenter(
        "configs/sam2.1/sam2.1_hiera_l.yaml",
        ckpt_env,
        device="cuda",
    )
    img = np.full((512, 512, 3), 240, dtype=np.uint8)
    img[180:320, 160:340] = 40  # dark synthetic object on light background
    req = SegmentRequest(prompts=[Prompt(box=(150, 170, 350, 330))])
    res = seg.segment(img, req)
    assert res.outcomes[0].status is OutcomeStatus.OK
    assert res.outcomes[0].mask is not None
    assert res.provenance.device == "cuda"
