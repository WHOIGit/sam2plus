"""sam2plus: SAM2 segmentation core shared by the Label Studio backend and ichthyoflow.

Top-level exports are torch-free. Import ``Segmenter`` from ``sam2plus.segmenter``
when running SAM2 (requires ``sam2plus[model]``).
"""

from sam2plus.cropper import CropMapper, WindowPlan, resolve_resize_target
from sam2plus.options import (
    MarginMode,
    PostprocessOptions,
    SegmentOptions,
    SubpatchingOptions,
    canonical_options_json,
    resolve_options,
)
from sam2plus.postprocess import (
    POLYGON_DEFAULTS,
    crop_tight,
    dilate_mask_px,
    draw_polygons,
    fill_holes,
    filter_components,
    mask_to_polygons,
    mask_to_rectangles,
    postprocess_region_mask,
    resolve_margin_px,
    round_half_up,
    tight_bbox,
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

__all__ = [
    "CropMapper",
    "MarginMode",
    "OutcomeStatus",
    "POLYGON_DEFAULTS",
    "PostprocessOptions",
    "Prompt",
    "PromptOutcome",
    "SegmentOptions",
    "SegmentProvenance",
    "SegmentRequest",
    "SegmentResult",
    "SubpatchingOptions",
    "TightMask",
    "WindowPlan",
    "canonical_options_json",
    "crop_tight",
    "dilate_mask_px",
    "draw_polygons",
    "fill_holes",
    "filter_components",
    "mask_to_polygons",
    "mask_to_rectangles",
    "postprocess_region_mask",
    "resolve_margin_px",
    "resolve_options",
    "resolve_resize_target",
    "round_half_up",
    "tight_bbox",
]
