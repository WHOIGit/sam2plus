"""Array-based prompt subpatching and fullframe downscaling for ``sam2plus``.

Torch-free: uses only NumPy and Pillow.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

import numpy as np
from PIL import Image, ImageColor

Point = tuple[int, int]
Dims = tuple[int, int]
Box = tuple[int, int, int, int]


def _resample(name: str):
    return getattr(getattr(Image, "Resampling", Image), name)


def _to_rgb_fill(padding_fill: str | tuple[int, int, int]) -> tuple[int, int, int]:
    if isinstance(padding_fill, str):
        rgb = ImageColor.getrgb(padding_fill)
        return (int(rgb[0]), int(rgb[1]), int(rgb[2]))
    return (int(padding_fill[0]), int(padding_fill[1]), int(padding_fill[2]))


def _ensure_rgb_array(img: np.ndarray | Image.Image) -> np.ndarray:
    if isinstance(img, Image.Image):
        arr = np.asarray(img.convert("RGB"))
    elif isinstance(img, np.ndarray):
        arr = img
    else:
        raise TypeError(f"expected RGB numpy ndarray or PIL Image, got {type(img).__name__}")
    if arr.ndim != 3 or arr.shape[2] != 3:
        raise ValueError(f"expected RGB image of shape (H, W, 3), got {arr.shape}")
    if arr.shape[0] <= 0 or arr.shape[1] <= 0:
        raise ValueError(f"image dimensions must be positive, got {arr.shape}")
    return arr


@dataclass(frozen=True)
class WindowPlan:
    """Planned crop window in working-image coordinates."""

    offset: Point  # (x0, y0), may be negative in padding mode
    size: Dims  # (cw, ch)
    used_subpatch: bool


class CropMapper:
    """Array-based window cropper and coordinate mapper for SAM2 subpatching."""

    def __init__(
        self,
        img: np.ndarray | Image.Image,
        crop_size: int | Dims = 1024,
        mode: Literal["default", "padding"] = "default",
        padding_fill: str | tuple[int, int, int] = (0, 0, 0),
        allow_oversize: bool = True,
        oversize_padding: float = 0.05,
    ) -> None:
        if isinstance(crop_size, int):
            crop_size = (crop_size, crop_size)
        if crop_size[0] <= 0 or crop_size[1] <= 0:
            raise ValueError("crop_size must be positive")
        if mode not in ("default", "padding"):
            raise ValueError(f"mode must be 'default' or 'padding', got {mode!r}")

        self.img: np.ndarray = _ensure_rgb_array(img)
        self._base_size: Dims = (int(crop_size[0]), int(crop_size[1]))
        self.size: Dims = self._base_size
        self.fill: tuple[int, int, int] = _to_rgb_fill(padding_fill)
        self.offset: Point = (0, 0)
        self.mode = mode
        self.allow_oversize = allow_oversize
        self.oversize_padding = 1.0 + float(oversize_padding)

    @property
    def image_size(self) -> Dims:
        """``(width, height)`` of the backing image."""
        return (int(self.img.shape[1]), int(self.img.shape[0]))

    @property
    def offx(self) -> int:
        return self.offset[0]

    @property
    def offy(self) -> int:
        return self.offset[1]

    def _prompt_dims(
        self,
        point_coords: Sequence[Point] | None = None,
        box: Box | None = None,
    ) -> tuple[Point, int, int]:
        """Return ``(center, width, height)`` describing a box or point-list prompt."""
        if box is not None:
            center = ((box[0] + box[2]) // 2, (box[1] + box[3]) // 2)
            width = box[2] - box[0]
            height = box[3] - box[1]
        elif point_coords:
            xs = [p[0] for p in point_coords]
            ys = [p[1] for p in point_coords]
            leftmost, rightmost = min(xs), max(xs)
            topmost, bottommost = min(ys), max(ys)
            center = ((leftmost + rightmost) // 2, (topmost + bottommost) // 2)
            width = rightmost - leftmost
            height = bottommost - topmost
        else:
            raise ValueError("Either point_coords or box must be provided")
        return center, int(width), int(height)

    def _oversize_side(self, width: int, height: int, *, base_size: Dims | None = None) -> float | None:
        size = base_size or self._base_size
        if width <= size[0] and height <= size[1]:
            return None
        return max(width, height) * self.oversize_padding

    def exceeds_image(
        self,
        point_coords: Sequence[Point] | None = None,
        box: Box | None = None,
    ) -> bool:
        """True when fitting this prompt would require a grown patch larger than min(W, H)."""
        _, width, height = self._prompt_dims(point_coords=point_coords, box=box)
        side = self._oversize_side(width, height)
        w, h = self.image_size
        return side is not None and side > min(w, h)

    def plan_window(
        self,
        point_coords: Sequence[Point] | None = None,
        box: Box | None = None,
    ) -> WindowPlan:
        """Compute window placement without mutating ``self._base_size``."""
        center, width, height = self._prompt_dims(point_coords=point_coords, box=box)
        w, h = self.image_size
        target_size = self._base_size

        side = self._oversize_side(width, height, base_size=self._base_size)
        if side is not None:
            if not self.allow_oversize:
                raise ValueError(
                    f"prompt region {(width, height)} exceeds patch size {self._base_size} "
                    "and subpatching.allow_oversize is false"
                )
            if side > min(w, h):
                return WindowPlan(offset=(0, 0), size=(w, h), used_subpatch=False)
            even_side = int(side)
            even_side -= even_side % 2
            even_side = max(2, even_side)
            target_size = (even_side, even_side)

        cw, ch = target_size
        cx, cy = center
        if self.mode == "padding" or w < cw or h < ch:
            x0 = cx - cw // 2
            y0 = cy - ch // 2
        else:
            x0 = max(0, min(cx - cw // 2, w - cw))
            y0 = max(0, min(cy - ch // 2, h - ch))

        return WindowPlan(offset=(int(x0), int(y0)), size=(cw, ch), used_subpatch=True)

    def extract_window(self, plan: WindowPlan) -> np.ndarray:
        """Slice (and pad if needed) the window described by *plan* as an RGB ndarray."""
        w, h = self.image_size
        x0, y0 = plan.offset
        cw, ch = plan.size
        x1, y1 = x0 + cw, y0 + ch

        if x0 >= 0 and y0 >= 0 and x1 <= w and y1 <= h:
            return np.ascontiguousarray(self.img[y0:y1, x0:x1])

        canvas = np.empty((ch, cw, 3), dtype=self.img.dtype)
        canvas[:, :] = self.fill

        src_x0 = max(0, x0)
        src_y0 = max(0, y0)
        src_x1 = min(w, x1)
        src_y1 = min(h, y1)

        if src_x1 > src_x0 and src_y1 > src_y0:
            dst_x0 = src_x0 - x0
            dst_y0 = src_y0 - y0
            dst_x1 = dst_x0 + (src_x1 - src_x0)
            dst_y1 = dst_y0 + (src_y1 - src_y0)
            canvas[dst_y0:dst_y1, dst_x0:dst_x1] = self.img[src_y0:src_y1, src_x0:src_x1]
        return canvas

    def crop(
        self,
        point_coords: Sequence[Point] | None = None,
        box: Box | None = None,
    ) -> np.ndarray:
        """Crop a window around *box* or *point_coords*, updating ``self.size`` and ``self.offset``."""
        center, width, height = self._prompt_dims(point_coords=point_coords, box=box)
        side = self._oversize_side(width, height, base_size=self.size)
        if side is not None:
            if not self.allow_oversize:
                raise ValueError(
                    f"prompt region {(width, height)} exceeds patch size {self.size} "
                    "and subpatching.allow_oversize is false"
                )
            even_side = int(side)
            even_side -= even_side % 2
            self.size = (even_side, even_side)

        if self.mode == "padding":
            return self.crop_with_padding(center)
        return self.crop_inside(center)

    def crop_with_padding(self, center: Point) -> np.ndarray:
        cx, cy = center
        cw, ch = self.size
        x0 = int(cx - cw // 2)
        y0 = int(cy - ch // 2)
        self.offset = (x0, y0)
        return self.extract_window(WindowPlan(offset=(x0, y0), size=(cw, ch), used_subpatch=True))

    def crop_inside(self, center: Point) -> np.ndarray:
        w, h = self.image_size
        cw, ch = self.size
        if w < cw or h < ch:
            return self.crop_with_padding(center)
        cx, cy = center
        x0 = int(max(0, min(cx - cw // 2, w - cw)))
        y0 = int(max(0, min(cy - ch // 2, h - ch)))
        self.offset = (x0, y0)
        return self.extract_window(WindowPlan(offset=(x0, y0), size=(cw, ch), used_subpatch=True))

    def polygons_crop_to_full(self, polygons):
        """Shift crop-coordinate polygons to full-image pixels, clamped to bounds."""
        w, h = self.image_size
        x0, y0 = self.offset
        return [
            [(min(max(x + x0, 0), w), min(max(y + y0, 0), h)) for x, y in polygon]
            for polygon in polygons
        ]

    def boxes_crop_to_full(self, boxes):
        """Shift crop-coordinate boxes to full-image pixels, clamped to bounds."""
        w, h = self.image_size
        x0, y0 = self.offset
        return [
            (
                min(max(left + x0, 0), w),
                min(max(top + y0, 0), h),
                min(max(right + x0, 0), w),
                min(max(bottom + y0, 0), h),
            )
            for left, top, right, bottom in boxes
        ]

    def mask_crop_to_full(self, mask_crop: np.ndarray) -> np.ndarray:
        """Paste a crop-coordinate binary mask onto a full-image array (utility for callers)."""
        w, h = self.image_size
        ch, cw = mask_crop.shape
        x0, y0 = self.offset

        mask_full = np.zeros((h, w), dtype=np.uint8)
        src_x0 = max(0, -x0)
        src_y0 = max(0, -y0)
        src_x1 = min(cw, w - x0)
        src_y1 = min(ch, h - y0)

        dst_x0 = max(0, x0)
        dst_y0 = max(0, y0)
        dst_x1 = dst_x0 + (src_x1 - src_x0)
        dst_y1 = dst_y0 + (src_y1 - src_y0)

        if src_x1 > src_x0 and src_y1 > src_y0:
            mask_full[dst_y0:dst_y1, dst_x0:dst_x1] = mask_crop[src_y0:src_y1, src_x0:src_x1]
        return mask_full


# --- Fullframe downscaling helpers -------------------------------------------


def resolve_resize_target(
    spec: float | int | Dims | None,
    image_size: Dims,
) -> Dims:
    """Resolve ``fullframe_resize`` against ``(width, height)``, rejecting upscaling."""
    width, height = image_size
    if spec is None:
        return image_size
    if isinstance(spec, float):
        target = (max(1, round(width * spec)), max(1, round(height * spec)))
    elif isinstance(spec, int):
        target = (spec, spec)
    else:
        target = (int(spec[0]), int(spec[1]))

    if target[0] > width or target[1] > height:
        raise ValueError(
            f"fullframe_resize target {target} would upscale source size {image_size}; "
            "only downscaling is allowed"
        )
    return target


def resize_image_array(image: np.ndarray, target_size: Dims) -> np.ndarray:
    """Downscale an RGB ndarray ``(H, W, 3)`` to ``target_size=(W, H)`` with LANCZOS."""
    h, w = image.shape[:2]
    if (w, h) == target_size:
        return image
    pil = Image.fromarray(image)
    resized = pil.resize(target_size, _resample("LANCZOS"))
    return np.asarray(resized)


def scale_point(point: Point, from_size: Dims, to_size: Dims) -> Point:
    sx = to_size[0] / from_size[0]
    sy = to_size[1] / from_size[1]
    return (int(round(point[0] * sx)), int(round(point[1] * sy)))


def scale_box(box: Box, from_size: Dims, to_size: Dims) -> Box:
    x1, y1 = scale_point((box[0], box[1]), from_size, to_size)
    x2, y2 = scale_point((box[2], box[3]), from_size, to_size)
    # Preserve positive extent if downscaling collapsed a very thin box
    if x2 <= x1:
        x2 = x1 + 1
    if y2 <= y1:
        y2 = y1 + 1
    return (x1, y1, x2, y2)


def map_window_mask_to_original_region(
    mask_crop: np.ndarray,
    window_offset: Point,
    working_size: Dims,
    original_size: Dims,
) -> tuple[np.ndarray, Point]:
    """Map a window-local mask back to a local boolean region in original-fullframe coordinates.

    Clips any padding-mode out-of-image pixels to ``working_size``, then scales
    only the clipped region back to ``original_size`` (NEAREST) when downscaling
    was used. Never allocates a full-size mask array.
    """
    work_w, work_h = working_size
    orig_w, orig_h = original_size
    ch, cw = mask_crop.shape
    x0, y0 = window_offset

    src_x0 = max(0, -x0)
    src_y0 = max(0, -y0)
    src_x1 = min(cw, work_w - x0)
    src_y1 = min(ch, work_h - y0)

    if src_x1 <= src_x0 or src_y1 <= src_y0:
        return np.zeros((0, 0), dtype=np.bool_), (0, 0)

    clipped = np.asarray(mask_crop[src_y0:src_y1, src_x0:src_x1] > 0, dtype=np.bool_)
    dst_x0 = max(0, x0)
    dst_y0 = max(0, y0)
    dst_x1 = dst_x0 + (src_x1 - src_x0)
    dst_y1 = dst_y0 + (src_y1 - src_y0)

    if working_size == original_size:
        return clipped, (dst_x0, dst_y0)

    sx = orig_w / work_w
    sy = orig_h / work_h
    orig_x0 = max(0, min(orig_w, int(round(dst_x0 * sx))))
    orig_y0 = max(0, min(orig_h, int(round(dst_y0 * sy))))
    orig_x1 = max(orig_x0, min(orig_w, int(round(dst_x1 * sx))))
    orig_y1 = max(orig_y0, min(orig_h, int(round(dst_y1 * sy))))

    if orig_x1 <= orig_x0 or orig_y1 <= orig_y0:
        return np.zeros((0, 0), dtype=np.bool_), (0, 0)

    target_w = orig_x1 - orig_x0
    target_h = orig_y1 - orig_y0
    pil_mask = Image.fromarray(clipped.astype(np.uint8) * 255)
    resized = pil_mask.resize((target_w, target_h), _resample("NEAREST"))
    return (np.asarray(resized) > 0), (orig_x0, orig_y0)
