"""Tests for mask postprocessing and optional vector utilities (Tasks 5.1-5.3)."""

from __future__ import annotations

import numpy as np
import pytest

from sam2plus.options import MarginMode, PostprocessOptions
from sam2plus.postprocess import (
    draw_polygons,
    fill_holes,
    filter_components,
    mask_to_polygons,
    mask_to_rectangles,
    postprocess_region_mask,
    resolve_margin_px,
    round_half_up,
)


# --- Task 5.1: filter_components & fill_holes --------------------------------


def test_filter_components_thresholds() -> None:
    mask = np.zeros((100, 100), dtype=np.uint8)
    mask[0:30, 0:30] = 1  # 900 px
    mask[40:60, 0:20] = 1  # 400 px
    mask[80:84, 0:5] = 1  # 20 px

    assert int(filter_components(mask, 0.0).sum()) == 900 + 400 + 20
    assert int(filter_components(mask, 1.0).sum()) == 900
    assert int(filter_components(mask, 0.4).sum()) == 900 + 400


def test_fill_holes_turns_ring_into_disc() -> None:
    ring = np.zeros((50, 50), dtype=np.uint8)
    ring[5:45, 5:45] = 1
    ring[15:35, 15:35] = 0  # 20x20 interior hole
    assert ring[25, 25] == 0

    filled = fill_holes(ring)
    assert filled[25, 25] == 1
    assert int(filled.sum()) == 40 * 40


# --- Task 5.2: margin resolution, dilation, order, clipping ------------------


def test_margin_resolution_spec_examples() -> None:
    # Mask mode on 100x60 tight box with margin=0.1 -> 0.1 * (100 + 60) / 4 = 4
    assert resolve_margin_px(0.1, MarginMode.MASK_HWAVG_FRACTION, mask_box=(0, 0, 100, 60)) == 4
    # Mask mode on 200x200 -> 10
    assert resolve_margin_px(0.1, MarginMode.MASK_HWAVG_FRACTION, mask_box=(0, 0, 200, 200)) == 10
    # Box mode uses prompt box (200x200 -> 10), ignoring smaller mask box
    assert (
        resolve_margin_px(
            0.1,
            MarginMode.BOX_HWAVG_FRACTION,
            mask_box=(10, 10, 30, 30),
            prompt_box=(0, 0, 200, 200),
        )
        == 10
    )
    # Box mode falls back to mask box for point-only prompts (prompt_box=None)
    assert (
        resolve_margin_px(
            0.1, MarginMode.BOX_HWAVG_FRACTION, mask_box=(0, 0, 100, 60), prompt_box=None
        )
        == 4
    )
    # Half rounds up: 2.5 -> 3 (not banker's rounding to 2!)
    assert round_half_up(2.5) == 3
    assert resolve_margin_px(0.1, MarginMode.MASK_HWAVG_FRACTION, mask_box=(0, 0, 50, 50)) == 3
    # Zero margin is 0 in any mode
    for mode in MarginMode:
        assert resolve_margin_px(0, mode, mask_box=(0, 0, 200, 200)) == 0
    # Integer pixels
    assert resolve_margin_px(7, MarginMode.PIXELS, mask_box=(0, 0, 10, 10)) == 7


def test_margin_follows_hole_filling_and_clips_at_image_edge() -> None:
    # Ring touching top-left edge (0, 0)
    ring = np.zeros((30, 30), dtype=np.uint8)
    ring[0:20, 0:20] = 1
    ring[5:15, 5:15] = 0

    opts = PostprocessOptions(fill_holes=True, margin=5, margin_mode=MarginMode.PIXELS)
    tight, radius = postprocess_region_mask(ring, origin=(0, 0), image_size=(22, 22), options=opts)
    assert tight is not None and radius == 5
    # Clipped to image bounds (22x22)
    assert tight.origin == (0, 0)
    assert tight.width <= 22 and tight.height <= 22
    # Interior hole was filled
    assert bool(tight.bitmap[10, 10]) is True


def test_zero_margin_leaves_mask_unchanged() -> None:
    src = np.zeros((20, 20), dtype=np.bool_)
    src[5:15, 4:14] = True
    tight, radius = postprocess_region_mask(
        src, origin=(10, 20), image_size=(100, 100), options=PostprocessOptions()
    )
    assert tight is not None and radius == 0
    assert tight.origin == (14, 25)
    assert tight.shape == (10, 10)
    assert tight.bitmap.all()


# --- Task 5.3: optional vector utilities -------------------------------------


def test_mask_to_polygons_rectangles_and_draw() -> None:
    mask = np.zeros((80, 100), dtype=np.uint8)
    mask[10:30, 15:45] = 1
    mask[45:70, 60:90] = 1

    rects = mask_to_rectangles(mask)
    assert rects == [(15, 10, 45, 30), (60, 45, 90, 70)]

    polys = mask_to_polygons(mask, epsilon=1.0, max_points=20)
    assert len(polys) == 2
    assert all(len(p) >= 3 for p in polys)

    rgb = np.zeros((80, 100, 3), dtype=np.uint8)
    drawn = draw_polygons(rgb, polys)
    assert drawn.shape == rgb.shape
    assert int(drawn[:, :, 1].sum()) > 0
