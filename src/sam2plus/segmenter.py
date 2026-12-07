"""SAM2 segmenter runtime: explicit inputs, lazy torch/SAM2 import, zero side effects."""

from __future__ import annotations

import hashlib
import importlib.metadata
import json
import os
import subprocess
from collections import defaultdict
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from sam2plus.cropper import (
    Box,
    CropMapper,
    Point,
    WindowPlan,
    map_window_mask_to_original_region,
    resize_image_array,
    resolve_resize_target,
    scale_box,
    scale_point,
)
from sam2plus.postprocess import postprocess_region_mask
from sam2plus.schemas import (
    OutcomeStatus,
    Prompt,
    PromptOutcome,
    SegmentProvenance,
    SegmentRequest,
    SegmentResult,
)


@dataclass(frozen=True)
class DebugArtifact:
    """Artifacts passed to an optional caller-supplied ``debug_hook``."""

    prompt_index: int
    window_image: np.ndarray
    raw_mask: np.ndarray
    score: float
    used_subpatch: bool
    window_offset: Point
    window_size: tuple[int, int]
    window_box: Box | None
    window_points: tuple[Point, ...] | None


DebugHook = Callable[[DebugArtifact], None]


def compute_file_sha256(path: str | Path) -> str:
    """Stream-compute the lowercase hexadecimal SHA-256 of a checkpoint file."""
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"checkpoint file not found: {p}")
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _git_short_commit(repo_dir: Path) -> str | None:
    if not (repo_dir / ".git").exists():
        return None
    try:
        out = subprocess.check_output(
            ["git", "-C", str(repo_dir), "rev-parse", "--short=12", "HEAD"],
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=2,
        ).strip()
    except Exception:
        return None
    return out or None


def detect_sam2plus_version() -> str:
    try:
        base = importlib.metadata.version("sam2plus")
    except importlib.metadata.PackageNotFoundError:
        base = "0.0.0"
    if "+" in base:
        return base
    commit = (os.environ.get("SAM2PLUS_COMMIT") or "").strip()
    if not commit:
        commit = _git_short_commit(Path(__file__).resolve().parents[2]) or ""
    if commit:
        return f"{base}+g{commit[:12]}"
    return base


def detect_sam2_commit() -> str | None:
    """Read the installed ``sam-2`` distribution's PEP 610 ``direct_url.json`` commit."""
    for dist_name in ("sam-2", "SAM-2", "sam2"):
        try:
            dist = importlib.metadata.distribution(dist_name)
        except importlib.metadata.PackageNotFoundError:
            continue
        raw = dist.read_text("direct_url.json")
        if not raw:
            return None
        try:
            info = json.loads(raw)
        except json.JSONDecodeError:
            return None
        vcs = info.get("vcs_info")
        if isinstance(vcs, dict):
            commit = vcs.get("commit_id")
            if isinstance(commit, str) and commit:
                return commit
        return None
    return None


def _prompt_outside_image(prompt: Prompt, image_size: tuple[int, int]) -> str | None:
    w, h = image_size
    if prompt.box is not None:
        x1, y1, x2, y2 = prompt.box
        if x2 <= 0 or y2 <= 0 or x1 >= w or y1 >= h:
            return f"prompt box {prompt.box} lies entirely outside image size {(w, h)}"
    if prompt.points is not None:
        if all(x < 0 or y < 0 or x >= w or y >= h for x, y in prompt.points):
            return f"prompt points lie entirely outside image size {(w, h)}"
    return None


class Segmenter:
    """Explicitly configured SAM2 segmenter with no hidden env vars or file writes.

    ``torch`` and ``sam2`` are imported lazily inside ``__init__``. When they
    are not installed, raises ``ImportError`` naming ``sam2plus[model]``.
    """

    def __init__(
        self,
        model_config: str,
        checkpoint_path: str | Path,
        *,
        device: str = "cuda",
        expected_sha256: str | None = None,
        _predictor: Any | None = None,
    ) -> None:
        if not model_config or not model_config.strip():
            raise ValueError("model_config must be a non-empty config name")
        ckpt = Path(checkpoint_path)
        actual_sha = compute_file_sha256(ckpt)
        if expected_sha256 is not None:
            want = expected_sha256.strip().lower()
            if actual_sha != want:
                raise ValueError(
                    f"checkpoint SHA-256 mismatch for {ckpt.name}: "
                    f"expected {want}, got {actual_sha}"
                )

        self._model_config = model_config
        self._checkpoint_path = ckpt
        self._checkpoint_sha256 = actual_sha
        self._device = device
        self._torch: Any | None = None

        if _predictor is not None:
            self._predictor = _predictor
        else:
            try:
                import torch
                from sam2.build_sam import build_sam2
                from sam2.sam2_image_predictor import SAM2ImagePredictor
            except ImportError as exc:
                raise ImportError(
                    "Running SAM2 requires optional dependencies; install `sam2plus[model]`."
                ) from exc

            self._torch = torch
            try:
                torch.use_deterministic_algorithms(True, warn_only=True)
            except Exception:
                pass
            model = build_sam2(model_config, str(ckpt), device=device)
            self._predictor = SAM2ImagePredictor(model)

        self._provenance = SegmentProvenance(
            sam2plus_version=detect_sam2plus_version(),
            sam2_commit=detect_sam2_commit(),
            model_config_name=model_config,
            checkpoint_name=ckpt.name,
            checkpoint_sha256=actual_sha,
            device=device,
        )

    @property
    def provenance(self) -> SegmentProvenance:
        return self._provenance

    def segment(
        self,
        image: np.ndarray,
        request: SegmentRequest,
        *,
        debug_hook: DebugHook | None = None,
    ) -> SegmentResult:
        """Segment a batch of prompts on one RGB image array ``(H, W, 3)``."""
        if not isinstance(image, np.ndarray) or image.ndim != 3 or image.shape[2] != 3:
            raise ValueError(
                f"image must be an RGB numpy array of shape (H, W, 3), got {getattr(image, 'shape', type(image))}"
            )
        orig_h, orig_w = int(image.shape[0]), int(image.shape[1])
        original_size = (orig_w, orig_h)
        opts = request.options

        # Validate resize (raises immediately on upscale) and downscale once if requested.
        working_size = resolve_resize_target(opts.fullframe_resize, original_size)
        working_image = (
            resize_image_array(image, working_size)
            if working_size != original_size
            else image
        )

        cropper = (
            CropMapper(
                working_image,
                crop_size=opts.subpatching.patch_size,
                mode=opts.subpatching.mode,
                padding_fill=opts.subpatching.padding_fill,
                allow_oversize=opts.subpatching.allow_oversize,
                oversize_padding=opts.subpatching.oversize_padding,
            )
            if opts.subpatching is not None
            else None
        )

        outcomes: dict[int, PromptOutcome] = {}
        # Group valid prompts by distinct window so set_image runs once per window.
        window_groups: dict[
            tuple[bool, Point, tuple[int, int]],
            list[tuple[int, Prompt, Box | None, tuple[Point, ...] | None, WindowPlan]],
        ] = defaultdict(list)

        for idx, prompt in enumerate(request.prompts):
            outside_err = _prompt_outside_image(prompt, original_size)
            if outside_err is not None:
                outcomes[idx] = PromptOutcome(
                    prompt_index=idx,
                    status=OutcomeStatus.FAILED,
                    reason=outside_err,
                    margin=opts.postprocess.margin,
                    margin_mode=opts.postprocess.margin_mode,
                )
                continue

            work_box = (
                scale_box(prompt.box, original_size, working_size)
                if prompt.box is not None and working_size != original_size
                else prompt.box
            )
            work_points = (
                tuple(scale_point(pt, original_size, working_size) for pt in prompt.points)
                if prompt.points is not None and working_size != original_size
                else prompt.points
            )

            if cropper is None:
                plan = WindowPlan(offset=(0, 0), size=working_size, used_subpatch=False)
            else:
                try:
                    plan = cropper.plan_window(point_coords=work_points, box=work_box)
                except ValueError as exc:
                    outcomes[idx] = PromptOutcome(
                        prompt_index=idx,
                        status=OutcomeStatus.FAILED,
                        reason=str(exc),
                        margin=opts.postprocess.margin,
                        margin_mode=opts.postprocess.margin_mode,
                    )
                    continue

            key = (plan.used_subpatch, plan.offset, plan.size)
            window_groups[key].append((idx, prompt, work_box, work_points, plan))

        # Run SAM2 once per distinct window.
        for (_used_subpatch, _offset, _size), items in window_groups.items():
            plan = items[0][4]
            window_img = (
                cropper.extract_window(plan)
                if (cropper is not None and plan.used_subpatch)
                else working_image
            )
            self._set_image(window_img)

            ox, oy = plan.offset
            for idx, orig_prompt, work_box, work_points, item_plan in items:
                win_box: Box | None = (
                    (work_box[0] - ox, work_box[1] - oy, work_box[2] - ox, work_box[3] - oy)
                    if work_box is not None
                    else None
                )
                win_points: tuple[Point, ...] | None = (
                    tuple((x - ox, y - oy) for x, y in work_points)
                    if work_points is not None
                    else None
                )

                try:
                    raw_mask, score = self._predict_one(
                        win_box=win_box,
                        win_points=win_points,
                        point_labels=orig_prompt.point_labels,
                    )
                except Exception as exc:
                    outcomes[idx] = PromptOutcome(
                        prompt_index=idx,
                        status=OutcomeStatus.FAILED,
                        reason=f"predictor error: {exc}",
                        used_subpatch=item_plan.used_subpatch,
                        window_offset=item_plan.offset if item_plan.used_subpatch else None,
                        window_size=item_plan.size if item_plan.used_subpatch else None,
                        margin=opts.postprocess.margin,
                        margin_mode=opts.postprocess.margin_mode,
                    )
                    continue

                if debug_hook is not None:
                    debug_hook(
                        DebugArtifact(
                            prompt_index=idx,
                            window_image=window_img,
                            raw_mask=raw_mask,
                            score=score,
                            used_subpatch=item_plan.used_subpatch,
                            window_offset=item_plan.offset,
                            window_size=item_plan.size,
                            window_box=win_box,
                            window_points=win_points,
                        )
                    )

                region_mask, region_origin = map_window_mask_to_original_region(
                    raw_mask,
                    item_plan.offset,
                    working_size,
                    original_size,
                )
                tight_mask, resolved_margin_px = postprocess_region_mask(
                    region_mask,
                    region_origin,
                    original_size,
                    opts.postprocess,
                    prompt_box=orig_prompt.box,
                )

                if tight_mask is None:
                    outcomes[idx] = PromptOutcome(
                        prompt_index=idx,
                        status=OutcomeStatus.EMPTY,
                        score=score,
                        used_subpatch=item_plan.used_subpatch,
                        window_offset=item_plan.offset if item_plan.used_subpatch else None,
                        window_size=item_plan.size if item_plan.used_subpatch else None,
                        margin=opts.postprocess.margin,
                        margin_mode=opts.postprocess.margin_mode,
                        resolved_margin_px=0,
                    )
                else:
                    outcomes[idx] = PromptOutcome(
                        prompt_index=idx,
                        status=OutcomeStatus.OK,
                        mask=tight_mask,
                        score=score,
                        used_subpatch=item_plan.used_subpatch,
                        window_offset=item_plan.offset if item_plan.used_subpatch else None,
                        window_size=item_plan.size if item_plan.used_subpatch else None,
                        margin=opts.postprocess.margin,
                        margin_mode=opts.postprocess.margin_mode,
                        resolved_margin_px=resolved_margin_px,
                    )

        ordered = tuple(outcomes[i] for i in range(len(request.prompts)))
        return SegmentResult(
            image_size=original_size,
            options=opts,
            outcomes=ordered,
            provenance=self._provenance,
        )

    def _set_image(self, image: np.ndarray) -> None:
        if self._torch is not None:
            with self._torch.inference_mode():
                self._predictor.set_image(image)
        else:
            self._predictor.set_image(image)

    def _predict_one(
        self,
        *,
        win_box: Box | None,
        win_points: tuple[Point, ...] | None,
        point_labels: tuple[int, ...] | None,
    ) -> tuple[np.ndarray, float]:
        box_arr = np.array(win_box, dtype=np.float32) if win_box is not None else None
        pts_arr = np.array(win_points, dtype=np.float32) if win_points is not None else None
        lbl_arr = np.array(point_labels, dtype=np.int32) if point_labels is not None else None

        if self._torch is not None:
            with self._torch.inference_mode():
                masks, scores, _logits = self._predictor.predict(
                    point_coords=pts_arr,
                    point_labels=lbl_arr,
                    box=box_arr,
                    multimask_output=False,
                )
        else:
            masks, scores, _logits = self._predictor.predict(
                point_coords=pts_arr,
                point_labels=lbl_arr,
                box=box_arr,
                multimask_output=False,
            )

        mask = np.asarray(masks[0] > 0, dtype=np.bool_)
        score = float(scores[0])
        return mask, score
