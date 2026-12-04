"""Mask postprocessing at original fullframe resolution, plus optional vector utilities.

Fixed pipeline order:
1. ``filter_components`` (8-connected)
2. ``fill_holes``
3. ``margin`` dilation (elliptical kernel, half-up rounded radius)
4. Clip to image bounds and crop tight

Torch-free: uses only NumPy and OpenCV.
"""

from __future__ import annotations

import math

import cv2
import numpy as np

from sam2plus.options import MarginMode, PostprocessOptions
from sam2plus.schemas import TightMask

PointF = tuple[float, float]
Polygon = list[PointF]
Box = tuple[int, int, int, int]

_EPSILON_SEARCH_STEPS = 12
POLYGON_DEFAULTS = {"epsilon": 1.0, "max_points": 100}


def round_half_up(value: float) -> int:
    """Round a non-negative float to nearest integer with halves rounded up."""
    return math.floor(value + 0.5)


def tight_bbox(mask: np.ndarray) -> Box | None:
    """Return tight ``(x1, y1, x2, y2)`` (exclusive bottom-right) of nonzero pixels, or None."""
    if mask.size == 0:
        return None
    ys, xs = np.nonzero(mask)
    if ys.size == 0:
        return None
    return (int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1)


def crop_tight(
    mask: np.ndarray,
    origin: tuple[int, int] = (0, 0),
) -> TightMask | None:
    """Crop a 2-D mask tightly and return a :class:`TightMask`, or None if empty."""
    box = tight_bbox(mask)
    if box is None:
        return None
    x1, y1, x2, y2 = box
    cropped = np.asarray(mask[y1:y2, x1:x2] > 0, dtype=np.bool_)
    return TightMask(origin=(origin[0] + x1, origin[1] + y1), bitmap=cropped)


def filter_components(mask: np.ndarray, size_threshold: float) -> np.ndarray:
    """Keep 8-connected components with area >= ``size_threshold * largest_area``.

    ``size_threshold == 0`` keeps every component; ``1`` keeps only the largest.
    """
    if size_threshold < 0:
        raise ValueError("size_threshold must be non-negative")
    mask_u8 = (mask > 0).astype(np.uint8)
    if size_threshold <= 0.0:
        return mask_u8
    count, labels, stats, _ = cv2.connectedComponentsWithStats(mask_u8, connectivity=8)
    if count <= 2:  # background + at most one component
        return mask_u8
    areas = stats[1:, cv2.CC_STAT_AREA]
    cutoff = size_threshold * float(areas.max())
    out = np.zeros_like(mask_u8)
    for label, area in enumerate(areas, start=1):
        if area >= cutoff:
            out[labels == label] = 1
    return out


def fill_holes(mask: np.ndarray) -> np.ndarray:
    """Fill every interior hole of every connected component."""
    mask_u8 = (mask > 0).astype(np.uint8)
    if not mask_u8.any():
        return mask_u8
    contours, _ = cv2.findContours(mask_u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    out = np.zeros_like(mask_u8)
    cv2.drawContours(out, contours, contourIdx=-1, color=1, thickness=cv2.FILLED)
    return out


def resolve_margin_px(
    margin: int | float,
    margin_mode: MarginMode,
    *,
    mask_box: Box,
    prompt_box: Box | None = None,
) -> int:
    """Resolve the dilation radius in whole fullframe pixels (half-up rounding)."""
    if margin == 0:
        return 0
    if margin_mode is MarginMode.PIXELS:
        if float(margin) != int(margin):
            raise ValueError(f"pixels margin_mode requires an integer margin, got {margin!r}")
        return int(margin)
    if margin_mode is MarginMode.MASK_HWAVG_FRACTION:
        w = mask_box[2] - mask_box[0]
        h = mask_box[3] - mask_box[1]
        return round_half_up(float(margin) * (w + h) / 4.0)
    if margin_mode is MarginMode.BOX_HWAVG_FRACTION:
        ref = prompt_box if prompt_box is not None else mask_box
        w = ref[2] - ref[0]
        h = ref[3] - ref[1]
        return round_half_up(float(margin) * (w + h) / 4.0)
    raise ValueError(f"unsupported margin_mode: {margin_mode!r}")


def dilate_mask_px(mask: np.ndarray, radius_px: int) -> np.ndarray:
    """Dilate a binary mask outward with an elliptical kernel of size ``(2r+1, 2r+1)``."""
    mask_u8 = (mask > 0).astype(np.uint8)
    if radius_px <= 0:
        return mask_u8
    kernel = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE, (2 * radius_px + 1, 2 * radius_px + 1)
    )
    return cv2.dilate(mask_u8, kernel, iterations=1)


def postprocess_region_mask(
    mask: np.ndarray,
    origin: tuple[int, int],
    image_size: tuple[int, int],
    options: PostprocessOptions,
    *,
    prompt_box: Box | None = None,
) -> tuple[TightMask | None, int]:
    """Run postprocessing at original fullframe resolution on a local mask region.

    Returns ``(tight_mask_or_None, resolved_margin_px)``. Only the local mask
    extent (plus any dilation margin clipped to ``image_size``) is allocated.
    """
    img_w, img_h = image_size
    ox, oy = origin

    if mask.size == 0:
        return None, 0

    # Clip input region to image bounds [0, img_w) x [0, img_h).
    rh, rw = mask.shape
    cx0 = max(0, -ox)
    cy0 = max(0, -oy)
    cx1 = min(rw, img_w - ox)
    cy1 = min(rh, img_h - oy)
    if cx1 <= cx0 or cy1 <= cy0:
        return None, 0

    work = (mask[cy0:cy1, cx0:cx1] > 0).astype(np.uint8)
    ox = max(0, ox)
    oy = max(0, oy)

    # 1. Component filtering
    work = filter_components(work, options.mask_size_threshold)

    # 2. Hole filling
    if options.fill_holes:
        work = fill_holes(work)

    # Check if empty after filtering & hole filling
    local_box = tight_bbox(work)
    if local_box is None:
        return None, 0

    # Tight crop before dilation to keep working canvas minimal
    lx1, ly1, lx2, ly2 = local_box
    work = work[ly1:ly2, lx1:lx2]
    ox += lx1
    oy += ly1
    full_mask_box = (ox, oy, ox + work.shape[1], oy + work.shape[0])

    # 3. Margin resolution & elliptical dilation (expanding only within image bounds)
    radius_px = resolve_margin_px(
        options.margin,
        options.margin_mode,
        mask_box=full_mask_box,
        prompt_box=prompt_box,
    )
    if radius_px > 0:
        pad_left = min(radius_px, ox)
        pad_top = min(radius_px, oy)
        pad_right = min(radius_px, img_w - (ox + work.shape[1]))
        pad_bottom = min(radius_px, img_h - (oy + work.shape[0]))
        work = np.pad(
            work,
            ((pad_top, pad_bottom), (pad_left, pad_right)),
            mode="constant",
            constant_values=0,
        )
        ox -= pad_left
        oy -= pad_top
        work = dilate_mask_px(work, radius_px)

    # 4. Tight crop into frozen TightMask
    return crop_tight(work, origin=(ox, oy)), radius_px


# --- Optional vector utilities (ported from LS backend) -----------------------


def _simplify(contour: np.ndarray, epsilon: float, max_points: int) -> np.ndarray:
    perimeter = cv2.arcLength(contour, True)
    base_eps = epsilon * perimeter if epsilon < 1.0 else float(epsilon)

    approx = cv2.approxPolyDP(contour, base_eps, True)
    if len(approx) <= max_points:
        return approx

    lo, hi = base_eps, max(base_eps, perimeter)
    best = approx
    for _ in range(_EPSILON_SEARCH_STEPS):
        mid = (lo + hi) / 2.0
        approx = cv2.approxPolyDP(contour, mid, True)
        if len(approx) <= max_points:
            best, hi = approx, mid
        else:
            lo = mid
    return best


def mask_to_polygons(
    mask: np.ndarray,
    epsilon: float = POLYGON_DEFAULTS["epsilon"],
    max_points: int = POLYGON_DEFAULTS["max_points"],
) -> list[Polygon]:
    """Return the external contours of ``mask`` as simplified polygons."""
    contours, _ = cv2.findContours(
        (mask > 0).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )
    polygons: list[Polygon] = []
    for contour in contours:
        if cv2.contourArea(contour) < 1.0:
            continue
        approx = _simplify(contour, epsilon, max_points)
        points = [(float(p[0][0]), float(p[0][1])) for p in approx]
        if len(points) >= 3:
            polygons.append(points)
    return polygons


def mask_to_rectangles(mask: np.ndarray) -> list[Box]:
    """Return 8-connected component bounding boxes as ``(x0, y0, x1, y1)``."""
    mask_u8 = (mask > 0).astype(np.uint8)
    count, _labels, stats, _ = cv2.connectedComponentsWithStats(mask_u8, connectivity=8)
    boxes: list[Box] = []
    for label in range(1, count):
        x = int(stats[label, cv2.CC_STAT_LEFT])
        y = int(stats[label, cv2.CC_STAT_TOP])
        w = int(stats[label, cv2.CC_STAT_WIDTH])
        h = int(stats[label, cv2.CC_STAT_HEIGHT])
        if w > 0 and h > 0:
            boxes.append((x, y, x + w, y + h))
    return boxes


def draw_polygons(
    rgb: np.ndarray,
    polygons: list[Polygon],
    line_thickness: int = 1,
    vertex_radius: int = 3,
) -> np.ndarray:
    """Return a copy of an RGB image with polygons drawn."""
    out = np.ascontiguousarray(rgb.copy())
    green = (0, 190, 0)
    for polygon in polygons:
        pts = np.array(polygon, dtype=np.int32).reshape(-1, 1, 2)
        cv2.polylines(out, [pts], isClosed=True, color=green, thickness=line_thickness)
    for polygon in polygons:
        for x, y in polygon:
            cv2.circle(out, (int(round(x)), int(round(y))), vertex_radius, green, -1)
    return out
