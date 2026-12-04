# sam2plus

SAM2 segmentation core: prompt subpatching for large images, fullframe-resolution
mask postprocessing, and strict typed request/result contracts.

Shared by two consumers that each translate to and from it:
- `ichthyoflow` (`ichthyoflow[sam2plus]`): ROI segmentation flow
- `labelstudio-mlbackend-sam2plus`: Label Studio ML backend (to be refactored onto this)

## Request & result contract

The base install (`sam2plus`) is **torch-free** and provides all schemas, option
resolution, subpatching, and postprocessing:

```python
from sam2plus import (
    MarginMode,
    PostprocessOptions,
    Prompt,
    SegmentOptions,
    SegmentRequest,
    SubpatchingOptions,
    canonical_options_json,
)

req = SegmentRequest(
    prompts=[
        Prompt(box=(900, 650, 1100, 850)),
        Prompt(points=[(950, 700), (1050, 800)], point_labels=[1, 0]),
    ],
    options=SegmentOptions(
        fullframe_resize=0.5,
        subpatching=SubpatchingOptions(patch_size=1024, mode="default", padding_fill="black"),
        postprocess=PostprocessOptions(
            mask_size_threshold=1.0,
            fill_holes=True,
            margin=0.1,
            margin_mode=MarginMode.MASK_HWAVG_FRACTION,
        ),
    ),
)

assert req.options.subpatching.patch_size == (1024, 1024)
assert req.options.subpatching.padding_fill == (0, 0, 0)
assert isinstance(canonical_options_json(req.options), bytes)
```

Running SAM2 requires the `[model]` extra (`torch`, `torchvision`, `sam-2`):

```python
from sam2plus.segmenter import Segmenter

segmenter = Segmenter(
    model_config="configs/sam2.1/sam2.1_hiera_l.yaml",
    checkpoint_path="/path/to/sam2.1_hiera_large.pt",
    device="cuda",
    expected_sha256="...",  # optional integrity check before loading
)
result = segmenter.segment(rgb_image_array, req)
```

## Option reference

All option models are frozen (`extra="forbid"`, `allow_inf_nan=False`) and
normalize equivalent inputs to one canonical form:

- `fullframe_resize`: `None` (default), float scale in `(0, 1]`, positive int
  (normalized to `[n, n]`), or `[width, height]`. Upscaling is rejected.
- `subpatching`: `SubpatchingOptions` (default enabled) or `None` (full frame):
  - `patch_size`: positive int or `[width, height]` → canonical `(width, height)` (default `(1024, 1024)`).
  - `mode`: `"default"` (clamp inside image; falls back to padding if image is smaller) or `"padding"` (keep prompt centered, fill outside).
  - `padding_fill`: color name/hex string or `[r, g, b]` → canonical `(r, g, b)` (default `(0, 0, 0)`).
  - `allow_oversize`: `bool` (default `True`); when `True`, oversized prompts grow to an even square `max(w, h) * (1 + oversize_padding)` (falling back to full frame if larger than `min(W, H)`).
  - `oversize_padding`: non-negative float (default `0.05`).
- `postprocess`: `PostprocessOptions` (runs at original fullframe resolution in fixed order: `filter_components` → `fill_holes` → `margin` → clip & tight crop):
  - `mask_size_threshold`: non-negative float (default `0.0`; `1.0` keeps only largest 8-connected component).
  - `fill_holes`: `bool` (default `False`).
  - `margin`: non-negative int/float (default `0`).
  - `margin_mode`: `"pixels"` (default; integer margin required), `"mask_hwavg_fraction"` (`f * (w_m + h_m) / 4`), or `"box_hwavg_fraction"` (`f * (w + h) / 4`, falling back to mask box for point-only prompts). Fractional radii round half-up.

## Outcomes & provenance

- `result.outcomes` contains one `PromptOutcome` per prompt in request order, with
  `status` in `ok | empty | failed`, `score`, `margin`/`margin_mode`/`resolved_margin_px`,
  and for `ok` outcomes a `TightMask(origin=(x, y), bitmap=bool_2d_array)`.
- `result.to_json_dict()` returns JSON-safe metadata with bitmaps excluded.
- `result.provenance` records `sam2plus_version`, `sam2_commit` (from PEP 610
  `direct_url.json`), `model_config_name`, `checkpoint_name`, `checkpoint_sha256`,
  and `device`.

## Setup

```bash
nix develop        # syncs .venv with --extra model (CUDA torch + SAM2)
uv run pytest      # runs CPU tests (model-marked GPU tests skip without CUDA + SAM2_TEST_CHECKPOINT)
```
