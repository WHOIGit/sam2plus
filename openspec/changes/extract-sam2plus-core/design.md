# Design

## Context

See proposal.md - Why. The code to extract lives in
`MLBACKENDS/labelstudio-mlbackend-sam2plus/src/app/`:

- `seg_cropper.py` (`CropMapper`): window cutting, `default`/`padding` modes,
  oversize growth, `exceeds_image` fallback test, mapping polygons, boxes and
  masks back to fullframe.
- `postprocess.py`: `filter_components`, `fill_holes`, `dilate_mask`,
  `mask_to_polygons`, `mask_to_rectangles`.
- `model.py`: resize helpers (`_resize_target`, `_scale_*`, `_resize_mask`) and
  the body of `SAM2Plus._sam_predict`; a module-level `build_sam2` predictor
  configured from `MODEL_CONFIG` / `MODEL_CHECKPOINT` environment variables.
- `schemas.py`: hand-written dataclass validation of `extra_params`.

That backend stays untouched; it will be refactored onto sam2plus later (its
`NOTE.txt` lists the plan). Packaging, the pinned `sam-2` source, its static
dependency metadata and the torch build settings are already in
`pyproject.toml` and are not redesigned here.

## Goals / Non-Goals

**Goals:**
- A consumer-neutral core both ichthyoflow and (later) the LS backend can use.
- Results that fully describe how each mask was made.
- A torch-free import surface for request building and validation.

**Non-Goals:**
- Label Studio result formats, brush RLE, `return_format` handling or the
  `extra_params` JSON contract (stay in the LS backend).
- Model file download or caching (the caller passes a local checkpoint path).
- Mask encodings such as COCO RLE (consumers encode the bitmap themselves).
- Multi-mask output and candidate comparison metrics.
- Video or multi-frame SAM2 features.

## Decisions

### Module layout and the torch boundary

`sam2plus.schemas`, `sam2plus.options`,
`sam2plus.cropper`, `sam2plus.postprocess` import only pydantic, numpy, pillow and
opencv-python-headless. `sam2plus.segmenter` imports torch and
`sam2` lazily inside the constructor and raises an `ImportError` naming
`sam2plus[model]` when they are absent. A test imports every torch-free module
in a subprocess with torch blocked from import.

*Alternative:* one module with guarded imports. Rejected: a stray top-level
import would silently pull torch into torch-free consumers; the subprocess test
catches that.

### Pydantic models replace the hand-written validator

The ~330-line `schemas.py` parser becomes frozen Pydantic v2 models with
`extra="forbid"` and `allow_inf_nan=False`. Union-typed inputs (`patch_size` as
int or pair, `fullframe_resize` as float/int/pair, `padding_fill` as name or
RGB) are accepted on input and normalized by validators to one canonical form,
so resolved options never depend on spelling. Strict numeric types
are used where the LS parser rejected bools (`StrictInt`, `StrictFloat`
unions), keeping its "bool is not a number" behaviour.

`margin` + `margin_mode` replace `dilate`. The LS backend's convention (float
means fraction of equivalent radius, int means pixels) is not carried over; its
future adapter translates `dilate=0.05` to `margin = 0.1` with
`margin_mode = "mask_hwavg_fraction"` (on a disc of diameter `d`, `0.05 * (d/2)`
equals `0.1 * (d + d) / 4`).

### Masks as tight bitmap plus origin

Outcomes hold a numpy boolean array and an `(x, y)` origin. Pydantic stores the
array with `arbitrary_types_allowed`; it is excluded from JSON serialization,
and a `to_json_dict()` helper gives the metadata without the bitmap. Pasting
into a full frame (what `mask_crop_to_full` does today) moves to consumers that
need it, avoiding a full-size array per prompt on large fullframes.

*Alternative:* return COCO RLE. Rejected: it adds pycocotools, and ichthyoflow
already normalizes bitmaps into its own canonical RLE.

### Postprocessing at fullframe resolution

The LS backend postprocesses at working (patch, possibly downscaled)
resolution. sam2plus postprocesses after mapping back to original resolution so
pixel margins are fullframe pixels and do not change with `fullframe_resize`.
Only the window's extent (plus the margin radius) is materialized, not the
whole frame. Results can differ slightly from the LS backend when
`fullframe_resize` is used; acceptable because the LS backend is not yet a
consumer.

### Margin implementation

Radius in pixels comes from the mode (see the mask-postprocessing spec); the
mask is dilated with an elliptical structuring element of size `2r+1`, as
`dilate_mask` does now. Half-up rounding is `floor(x + 0.5)`, not Python's
`round` (banker's rounding). `mask_hwavg_fraction` uses the mask's tight box
after filtering and hole filling; `box_hwavg_fraction` uses the prompt's box
when given (or the mask's tight box for point-only prompts).

### No parameter hash here

sam2plus does not hash its options. It returns the resolved options in one
canonical form, plus versions (sam2plus, SAM2 commit) and model identity
(config name, checkpoint SHA-256) in provenance. A consumer that needs a
parameter hash or recipe identity computes it from those, the same way for
every producer (ichthyoflow does this for sati and sam2plus alike).

### Provenance sources

- sam2plus version: `importlib.metadata.version("sam2plus")`.
- SAM2 commit: the installed `sam-2` distribution's PEP 610 `direct_url.json`
  (`vcs_info.commit_id`); null if absent.
- Checkpoint SHA-256: streamed over the file at construction, or verified
  against a caller-supplied value (callers with a hash-checked cache pass it to
  avoid re-reading a ~900 MB file).

### Batches and one image load

A request is one image and many prompts. The segmenter computes each window,
calls `set_image` once per distinct window (prompts sharing a window, such as
full-frame fallbacks, reuse its embedding), predicts with
`multimask_output=False`, and maps, postprocesses and tightens each mask.

### Tests

CPU-only by default: a fake predictor returns scripted masks and scores so
windowing, mapping, postprocessing, outcomes and provenance are tested without
SAM2. Ported: `test_seg_cropper.py` (geometry) and the option-validation cases
of `test_schemas.py` (rewritten for the Pydantic models and the new margin
fields). Real-model tests are marked `model` and skip without CUDA or a
checkpoint path in an environment variable read only by the test.

## Risks / Trade-offs

- [GPU kernels are not always bit-reproducible] → determinism is required for
  the same device type; tests pin it on CPU with the fake predictor and, for the
  real model, compare repeat runs on one device. Enable torch deterministic
  algorithms in the segmenter where supported.
- [Pinned SAM2 metadata drifts from the commit] → `pyproject.toml` comment
  already ties the `[[tool.uv.dependency-metadata]]` block to the pinned
  commit; bump both together.
- [Behaviour differs from the LS backend (fullframe-resolution postprocessing,
  margin semantics)] → documented here; the LS refactor will translate options
  and re-check with its API tests.
- [Large windows (oversize) use more memory] → only the window and margin
  extent are materialized; full-frame fallback is per prompt.

## Migration Plan

New library; no migration. The LS backend keeps its own copy until its refactor.
ichthyoflow consumes sam2plus through its `[sam2plus]` extra once this change is
implemented.
