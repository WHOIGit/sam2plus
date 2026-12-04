"""Tests for option models, canonical resolution, and request/result schemas (Tasks 2.1, 2.2, 3.1)."""

from __future__ import annotations

import math

import numpy as np
import pytest
from pydantic import ValidationError

from sam2plus.options import (
    MarginMode,
    PostprocessOptions,
    SegmentOptions,
    SubpatchingOptions,
    canonical_options_json,
    resolve_options,
)
from sam2plus.schemas import (
    OutcomeStatus,
    Prompt,
    PromptOutcome,
    SegmentProvenance,
    SegmentRequest,
    SegmentResult,
    TightMask,
)

SHA = "a" * 64


# --- Contracts are frozen & extra="forbid" -----------------------------------


def test_unknown_option_rejected_naming_field() -> None:
    with pytest.raises(ValidationError, match="dilate"):
        PostprocessOptions(dilate=0.05)  # type: ignore[call-arg]
    with pytest.raises(ValidationError, match="patch_resize"):
        SubpatchingOptions(patch_resize=[512, 384])  # type: ignore[call-arg]
    with pytest.raises(ValidationError, match="bogus"):
        SubpatchingOptions(patch_size=1024, bogus=True)  # type: ignore[call-arg]
    with pytest.raises(ValidationError, match="extra_key"):
        SegmentOptions(extra_key=1)  # type: ignore[call-arg]


def test_models_are_frozen() -> None:
    req = SegmentRequest(prompts=[Prompt(box=(0, 0, 10, 10))])
    with pytest.raises(ValidationError):
        req.prompts = ()  # type: ignore[misc]
    with pytest.raises(ValidationError):
        req.options.postprocess.margin = 5  # type: ignore[misc]


# --- Option validation & canonicalization ------------------------------------


def test_defaults_are_written_out_and_canonical() -> None:
    opts = resolve_options(None)
    assert opts.fullframe_resize is None
    assert opts.subpatching is not None
    assert opts.subpatching.patch_size == (1024, 1024)
    assert opts.subpatching.mode == "default"
    assert opts.subpatching.padding_fill == (0, 0, 0)
    assert opts.subpatching.allow_oversize is True
    assert opts.subpatching.oversize_padding == 0.05
    assert opts.postprocess.mask_size_threshold == 0.0
    assert opts.postprocess.fill_holes is False
    assert opts.postprocess.margin == 0
    assert opts.postprocess.margin_mode is MarginMode.PIXELS


def test_equivalent_options_resolve_identically() -> None:
    # Integer patch_size equals its pair
    a = SegmentOptions(subpatching=SubpatchingOptions(patch_size=1024, padding_fill="black"))
    b = SegmentOptions(subpatching=SubpatchingOptions(patch_size=[1024, 1024], padding_fill=[0, 0, 0]))
    assert a == b
    assert canonical_options_json(a) == canonical_options_json(b)

    # Omitted margin equals explicit margin=0, margin_mode="pixels"
    c = SegmentOptions()
    d = SegmentOptions(postprocess=PostprocessOptions(margin=0, margin_mode="pixels"))
    assert c == d
    assert canonical_options_json(c) == canonical_options_json(d)

    # Integer and float margins in mask_hwavg_fraction serialize to identical canonical JSON
    e = SegmentOptions(postprocess=PostprocessOptions(margin=0, margin_mode="mask_hwavg_fraction"))
    f = SegmentOptions(postprocess=PostprocessOptions(margin=0.0, margin_mode="mask_hwavg_fraction"))
    assert e == f
    assert canonical_options_json(e) == canonical_options_json(f)

    # fullframe_resize int square equals [n, n]
    g = SegmentOptions(fullframe_resize=2048)
    h = SegmentOptions(fullframe_resize=[2048, 2048])
    assert g == h
    assert canonical_options_json(g) == canonical_options_json(h)


@pytest.mark.parametrize("bad_resize", [0, -1, 1.2, 0.0, -0.5, True, False, [2048], [2048, 0], [True, 100], math.nan, math.inf])
def test_bad_fullframe_resize_rejected(bad_resize) -> None:
    with pytest.raises(ValidationError):
        SegmentOptions(fullframe_resize=bad_resize)


@pytest.mark.parametrize("good_resize,expected", [(0.5, 0.5), (1.0, 1.0), (2048, (2048, 2048)), ([2048, 1024], (2048, 1024))])
def test_good_fullframe_resize_accepted(good_resize, expected) -> None:
    assert SegmentOptions(fullframe_resize=good_resize).fullframe_resize == expected


@pytest.mark.parametrize("bad_patch", [0, -10, True, 1024.5, [1024], [1024, 0], [True, 1024]])
def test_bad_patch_size_rejected(bad_patch) -> None:
    with pytest.raises(ValidationError):
        SubpatchingOptions(patch_size=bad_patch)


@pytest.mark.parametrize("bad_fill", ["not-a-color", [0, 0], [0, 0, 256], [-1, 0, 0], [True, 0, 0]])
def test_bad_padding_fill_rejected(bad_fill) -> None:
    with pytest.raises(ValidationError):
        SubpatchingOptions(padding_fill=bad_fill)


def test_non_finite_bool_negative_and_fractional_pixel_margins_rejected() -> None:
    for bad in (math.nan, math.inf, -math.inf, -0.1, True):
        with pytest.raises(ValidationError):
            PostprocessOptions(mask_size_threshold=bad)
        with pytest.raises(ValidationError):
            PostprocessOptions(margin=bad, margin_mode=MarginMode.MASK_HWAVG_FRACTION)
        with pytest.raises(ValidationError):
            SubpatchingOptions(oversize_padding=bad)

    with pytest.raises(ValidationError, match="integer"):
        PostprocessOptions(margin=2.5, margin_mode=MarginMode.PIXELS)

    # Integral float 2.0 in pixels mode normalizes cleanly to int 2
    assert PostprocessOptions(margin=2.0, margin_mode=MarginMode.PIXELS).margin == 2

    with pytest.raises(ValidationError):
        PostprocessOptions(fill_holes="yes")  # type: ignore[arg-type]
    with pytest.raises(ValidationError):
        SubpatchingOptions(allow_oversize=1)  # type: ignore[arg-type]


# --- Prompt, Request, TightMask, Outcome, Result -----------------------------


def test_prompt_and_request_validation() -> None:
    p_box = Prompt(box=(10, 20, 50, 80))
    p_pts = Prompt(points=[(10, 20), (30, 40)], point_labels=[1, 0])
    p_both = Prompt(box=(10, 20, 50, 80), points=[(25, 35)], point_labels=[1])
    req = SegmentRequest(prompts=[p_box, p_pts, p_both])
    assert len(req.prompts) == 3

    # Degenerate box rejected
    with pytest.raises(ValidationError):
        Prompt(box=(10, 20, 10, 40))
    with pytest.raises(ValidationError):
        Prompt(box=(10, 40, 20, 30))

    # Mismatched points / labels rejected
    with pytest.raises(ValidationError):
        Prompt(points=[(1, 1), (2, 2), (3, 3)], point_labels=[1, 0])
    with pytest.raises(ValidationError):
        Prompt(points=[(1, 1)])
    with pytest.raises(ValidationError):
        Prompt(point_labels=[1])

    # Empty prompt rejected
    with pytest.raises(ValidationError):
        Prompt()

    # Empty batch rejected
    with pytest.raises(ValidationError):
        SegmentRequest(prompts=[])


def test_tight_mask_validation_and_json_exclusion() -> None:
    good = np.zeros((4, 5), dtype=np.bool_)
    good[0, 2] = good[3, 1] = good[1, 0] = good[2, 4] = True
    tm = TightMask(origin=(1003, 2002), bitmap=good)
    assert tm.shape == (4, 5)
    assert tm.bbox == (1003, 2002, 1008, 2006)
    assert tm.area_px == 4
    # Read-only bitmap
    with pytest.raises(ValueError):
        tm.bitmap[0, 0] = True

    # Untight bitmap (empty border row) rejected
    untight = np.zeros((5, 5), dtype=np.bool_)
    untight[1:4, 1:4] = True
    with pytest.raises(ValidationError, match="tightly cropped"):
        TightMask(origin=(0, 0), bitmap=untight)

    # Wrong dtype rejected
    with pytest.raises(ValidationError, match="bool"):
        TightMask(origin=(0, 0), bitmap=np.ones((2, 2), dtype=np.uint8))

    # SegmentResult.to_json_dict excludes bitmap
    outcome = PromptOutcome(
        prompt_index=0,
        status=OutcomeStatus.OK,
        mask=tm,
        score=0.95,
        margin=0,
        margin_mode=MarginMode.PIXELS,
        resolved_margin_px=0,
    )
    res = SegmentResult(
        image_size=(2000, 1500),
        options=SegmentOptions(),
        outcomes=(outcome,),
        provenance=SegmentProvenance(
            sam2plus_version="0.0.0",
            sam2_commit="abc123",
            model_config_name="configs/sam2.1/sam2.1_hiera_l.yaml",
            checkpoint_name="sam2.1_hiera_large.pt",
            checkpoint_sha256=SHA,
            device="cpu",
        ),
    )
    d = res.to_json_dict()
    assert "bitmap" not in d["outcomes"][0]["mask"]
    assert d["outcomes"][0]["mask"]["origin"] == [1003, 2002]


def test_outcome_invariants() -> None:
    with pytest.raises(ValidationError):
        PromptOutcome(prompt_index=0, status=OutcomeStatus.OK, score=0.9)  # missing mask
    with pytest.raises(ValidationError):
        PromptOutcome(prompt_index=0, status=OutcomeStatus.FAILED)  # missing reason
    with pytest.raises(ValidationError):
        PromptOutcome(prompt_index=0, status=OutcomeStatus.EMPTY)  # missing score
