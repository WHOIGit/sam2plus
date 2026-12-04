"""Tests for array-based prompt subpatching and fullframe downscaling (Tasks 4.1, 4.2)."""

from __future__ import annotations

import numpy as np
import pytest

from sam2plus.cropper import (
    CropMapper,
    map_window_mask_to_original_region,
    resize_image_array,
    resolve_resize_target,
    scale_box,
    scale_point,
)


def make_image(width: int = 2000, height: int = 1500, value: int = 128) -> np.ndarray:
    return np.full((height, width, 3), value, dtype=np.uint8)


# --- Ported from test_seg_cropper.py -----------------------------------------


def test_crop_inside_default_mode_clamps_offset_to_bounds() -> None:
    cm = CropMapper(make_image(), crop_size=1024)
    patch = cm.crop(box=(900, 650, 1100, 850))  # center (1000, 750)
    assert patch.shape == (1024, 1024, 3)
    assert cm.offset == (488, 238)


def test_crop_point_coords_uses_prompt_bounding_box() -> None:
    cm = CropMapper(make_image(), crop_size=1024)
    patch = cm.crop([(900, 650), (1100, 850)])
    assert patch.shape == (1024, 1024, 3)
    assert cm.offset == (488, 238)


def test_crop_requires_a_prompt() -> None:
    cm = CropMapper(make_image())
    with pytest.raises(ValueError, match="Either point_coords or box"):
        cm.crop()


def test_default_mode_clamps_near_right_edge() -> None:
    cm = CropMapper(make_image(2000, 1500), crop_size=1024, mode="default")
    cm.crop(box=(1850, 650, 1980, 850))
    assert cm.offset[0] + cm.size[0] == 2000


def test_padding_mode_allows_negative_offset_and_fills_outside() -> None:
    img = make_image(2000, 1500, value=200)
    cm = CropMapper(img, crop_size=1024, mode="padding", padding_fill=(10, 20, 30))
    patch = cm.crop(box=(0, 0, 100, 100))  # center (50, 50)
    assert patch.shape == (1024, 1024, 3)
    assert cm.offset == (50 - 512, 50 - 512)
    # Out-of-image area filled with padding color
    assert tuple(patch[0, 0]) == (10, 20, 30)
    # In-image area copied from source image
    assert tuple(patch[512, 512]) == (200, 200, 200)


def test_default_mode_falls_back_to_padding_when_image_smaller_than_patch() -> None:
    img = make_image(500, 400, value=150)
    cm = CropMapper(img, crop_size=1024, mode="default", padding_fill=(1, 2, 3))
    patch = cm.crop(box=(200, 150, 300, 250))  # center (250, 200)
    assert patch.shape == (1024, 1024, 3)
    assert cm.offset == (250 - 512, 200 - 512)
    assert tuple(patch[0, 0]) == (1, 2, 3)


def test_oversize_box_grows_patch_to_even_square() -> None:
    cm = CropMapper(make_image(), crop_size=1024, oversize_padding=0.05)
    patch = cm.crop(box=(400, 200, 1600, 1400))  # 1200x1200 > 1024
    assert cm.size == (1260, 1260)
    assert patch.shape == (1260, 1260, 3)


def test_oversize_growth_rounds_down_to_even() -> None:
    cm = CropMapper(make_image(4000, 4000), crop_size=1024, oversize_padding=0.05)
    cm.crop(box=(0, 0, 1238, 1238))  # 1238 * 1.05 = 1299.9 -> 1299 -> 1298
    assert cm.size == (1298, 1298)


def test_allow_oversize_false_rejects_oversized_prompt() -> None:
    cm = CropMapper(make_image(), crop_size=1024, allow_oversize=False)
    with pytest.raises(ValueError, match="exceeds patch size"):
        cm.crop(box=(400, 200, 1600, 1400))


def test_exceeds_image_predicate_and_fullframe_fallback_plan() -> None:
    cm = CropMapper(make_image(2000, 1500), crop_size=1024, oversize_padding=0.05)
    assert cm.exceeds_image(box=(900, 650, 1100, 850)) is False
    assert cm.exceeds_image(box=(400, 200, 1600, 1400)) is False
    assert cm.exceeds_image(box=(100, 100, 1550, 300)) is True
    assert cm.exceeds_image(point_coords=[(10, 10), (1990, 290)]) is True

    plan = cm.plan_window(box=(100, 100, 1550, 300))
    assert plan.used_subpatch is False
    assert plan.offset == (0, 0) and plan.size == (2000, 1500)


def test_coordinate_mapping_back_to_full_image() -> None:
    cm = CropMapper(make_image(), crop_size=1024)
    cm.crop(box=(900, 650, 1100, 850))  # offset (488, 238)

    mask_crop = np.zeros((1024, 1024), dtype=np.uint8)
    mask_crop[20:30, 10:20] = 1
    mask_full = cm.mask_crop_to_full(mask_crop)
    assert mask_full.shape == (1500, 2000)
    assert mask_full[258:268, 498:508].sum() == 100

    assert cm.polygons_crop_to_full([[(0, 0), (10, 0), (10, 10)]]) == [
        [(488, 238), (498, 238), (498, 248)]
    ]
    assert cm.boxes_crop_to_full([(0, 0, 10, 10)]) == [(488, 238, 498, 248)]


# --- Fullframe downscaling (Task 4.2) ----------------------------------------


def test_half_scale_downscale_and_mask_upscale_back() -> None:
    orig_size = (4000, 3000)
    work_size = resolve_resize_target(0.5, orig_size)
    assert work_size == (2000, 1500)

    small_img = resize_image_array(make_image(400, 300), (200, 150))
    assert small_img.shape == (150, 200, 3)

    assert scale_point((100, 200), (4000, 3000), (2000, 1500)) == (50, 100)
    assert scale_box((100, 200, 300, 400), (4000, 3000), (2000, 1500)) == (50, 100, 150, 200)

    # Map a 10x10 window mask in working coords (2000x1500) back to original (4000x3000)
    win_mask = np.zeros((100, 100), dtype=np.bool_)
    win_mask[10:20, 30:40] = True
    region, origin = map_window_mask_to_original_region(
        win_mask, window_offset=(50, 100), working_size=(2000, 1500), original_size=(4000, 3000)
    )
    assert origin == (100, 200)
    assert region.shape == (200, 200)
    assert region[20:40, 60:80].all()
    assert int(region.sum()) == 400  # 10x10 doubled in both axes = 20x20


def test_upscaling_refused() -> None:
    with pytest.raises(ValueError, match="upscale"):
        resolve_resize_target((5000, 5000), (4000, 3000))
    with pytest.raises(ValueError, match="upscale"):
        resolve_resize_target(5000, (4000, 3000))
