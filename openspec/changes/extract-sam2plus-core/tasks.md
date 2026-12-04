# Tasks

## 1. Package setup

- [x] 1.1 Add `rfc8785` to the base dependencies in `pyproject.toml`, re-run `uv lock`, and verify `uv lock --check` passes
- [x] 1.2 Create the module skeleton (`schemas`, `options`, `cropper`, `postprocess`, `segmenter`) and add a test that imports every module except `segmenter` in a subprocess with torch and `sam2` blocked; verify it passes

## 2. Contracts and options

- [x] 2.1 Implement the frozen, `extra="forbid"` option models (subpatching, fullframe_resize, postprocess with margin/margin_mode) with normalization to canonical forms; verify with tests for every validation scenario in the segmentation-contracts and mask-postprocessing specs, including the ported option cases from the LS backend's `test_schemas.py`
- [x] 2.2 Implement prompt, request, outcome (`ok`/`empty`/`failed`) and result models with provenance and the bitmap+origin mask (tightness checked); verify with tests for the prompt, batch, outcome and tight-mask scenarios
- [x] 2.3 Document the request/result contract and option reference in `README.md`; verify the README examples validate in a doctest or test

## 3. Canonical options

- [x] 3.1 Implement option resolution to the canonical form; verify with tests for int vs pair patch size, omitted vs explicit defaults, int vs float margins serializing to the same canonical JSON, and NaN rejection

## 4. Subpatching

- [x] 4.1 Port `CropMapper` window logic to array-based windowing (default/padding modes, oversize growth, full-frame fallback test) and port `test_seg_cropper.py`; verify the ported tests and the prompt-subpatching window, edge and oversize scenarios pass
- [x] 4.2 Implement fullframe downscaling (scale, square size, width/height; upscale rejected) with prompt scaling and mask upscaling back to original resolution; verify with tests for the half-scale and upscale-refused scenarios

## 5. Postprocessing

- [x] 5.1 Port `filter_components` and `fill_holes`; verify the component-threshold and ring-to-disc scenarios
- [x] 5.2 Implement margin radius resolution (`pixels`, `mask_hwavg_fraction`, `box_hwavg_fraction`; `f * (w + h) / 4`, half-up rounding) and elliptical dilation, plus clipping and tight cropping; verify the tight-box, prompt-box, rounding, zero-margin, integer-pixels and clipping scenarios
- [x] 5.3 Keep `mask_to_polygons` / `mask_to_rectangles` as optional utilities with their existing tests ported; verify those tests pass

## 6. Segmenter runtime

- [x] 6.1 Implement the segmenter: lazy torch/SAM2 import with the `sam2plus[model]` error, construction from config name + checkpoint path + device, checkpoint SHA-256 streaming or verification, provenance (version, SAM2 commit via PEP 610, config, checkpoint); verify with tests for the missing-extra message and checkpoint mismatch
- [x] 6.2 Implement request execution: per-window `set_image`, `multimask_output=False`, mapping back, postprocessing, per-prompt outcomes, optional debug hook, no file writes; verify with fake-predictor tests for batch outcomes, failed/empty prompts, debug hook calls, no files written and repeat-run identity
- [ ] 6.3 Add `model`-marked tests that run `sam2.1_hiera_large` on a fixture image when CUDA and a checkpoint are available (skipped otherwise); verify they pass on the GPU dev machine and skip cleanly on CPU

## 7. Integration check

- [ ] 7.1 Run the full test suite on CPU (model tests skipped) and on the GPU dev machine, and verify a box prompt on a real ichthyolith fullframe returns a tight mask whose placement matches the box
