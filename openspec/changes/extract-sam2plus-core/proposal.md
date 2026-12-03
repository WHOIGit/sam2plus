# Proposal

## Why

The SAM2 subpatching, prompt handling and mask postprocessing in
`MLBACKENDS/labelstudio-mlbackend-sam2plus` are wanted outside Label Studio:
the ichthyoflow pipeline needs the same masks, with recorded recipes, from a
Prefect worker. Today that logic is tangled with Label Studio task parsing, a
module-level predictor and debug files written to `/cache`, so it can only be
used through the LS backend.

## What Changes

- New library `sam2plus` with its own typed request and result contracts: a
  fullframe image plus a batch of prompts in, one mask (tight crop bitmap plus
  fullframe origin) and score per prompt out, with the resolved options and a
  provenance block.
- Subpatching extracted from the LS backend's `CropMapper`: a window around each
  prompt, oversize growth, `default`/`padding` modes, optional downscaling of the
  fullframe, and mapping masks back to fullframe coordinates.
- Mask postprocessing extracted (component filter, hole filling) with the LS
  backend's `dilate` replaced by `margin` plus an explicit `margin_mode`
  (`pixels`, `mask_area_fraction`, `box_area_fraction`) whose fractions mean
  fractional area growth.
- A parameter hash over the fully resolved options (RFC 8785 canonical JSON),
  so consumers can derive a recipe reference.
- A `Segmenter` runtime built from an explicit model config and checkpoint, with
  no file I/O and no global state; SAM2 runs with `multimask_output=False`.
- torch and SAM2 behind the `[model]` extra; everything else imports without
  them. Python >= 3.11.
- The LS backend is **not** changed by this change; it moves onto sam2plus later.

## Capabilities

### New Capabilities

- `segmentation-contracts`: the request and result schemas, validation rules,
  per-prompt outcomes and the provenance a result carries.
- `prompt-subpatching`: how a window is cut from the fullframe around each
  prompt, how oversized prompts and image edges are handled, optional fullframe
  downscaling, and how masks map back to fullframe coordinates.
- `mask-postprocessing`: component filtering, hole filling and margins
  (modes, formulas, rounding, clipping) applied to each mask.
- `parameter-hashing`: the canonical, order- and type-stable hash of resolved
  options that identifies an inference configuration.
- `segmenter-runtime`: model loading from explicit inputs, batch execution,
  device selection, optional debug hook, and the torch-optional import boundary.

### Modified Capabilities

None (new repository).

## Impact

- New package `src/sam2plus/` with `schemas`, `options`, `hashing`, `cropper`,
  `postprocess` (torch-free) and `segmenter` (needs `[model]`).
- Dependencies: base pydantic, numpy, pillow, opencv-python-headless, rfc8785;
  `[model]` adds torch, torchvision and `sam-2` (pinned commit and uv settings
  already in `pyproject.toml`).
- Consumers: `ichthyoflow[sam2plus]` (segmentation worker flow) now; the Label
  Studio backend later (its `extra_params` contract will be translated by that
  backend, not by sam2plus).
- Tests ported from the LS backend: `test_seg_cropper.py` and the option parts
  of `test_schemas.py`.
