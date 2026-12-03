# sam2plus

SAM2 segmentation core, shared by two consumers that each translate to it:

- [`MLBACKENDS/labelstudio-mlbackend-sam2plus`](../MLBACKENDS/labelstudio-mlbackend-sam2plus):
  Label Studio tasks and `extra_params` in, LS results out (to be refactored onto this later)
- [`ichthyoflow-roiseg-sam2plus`](../ichthyoflow-roiseg-sam2plus): ichthyoflow
  segmentation requests in, mask geometry out

Scaffold only: the code is to be extracted from the Label Studio backend's
`src/app/` (`seg_cropper.py`, `postprocess.py`, the resize helpers and the core
of `SAM2Plus._sam_predict` in `model.py`, and the options in `schemas.py`).

## Design rules

1. **Own Pydantic schemas** (`SegmentRequest`, `SegmentResult`), with
   `extra="forbid"`. No dependency on ichthyoflow or Label Studio; consumers translate.
2. **Masks come back as a crop plus its fullframe origin**, never pasted into a
   full-size array; consumers paste if they need to.
3. **Results record everything that determines the mask**: sam2plus version,
   SAM2 commit, checkpoint/model config, and the resolved options, so a
   consumer can derive a recipe reference from them.
4. **No I/O or global state**: an image array and a request in, a result out.
   The model is a `Segmenter` built from an explicit config and checkpoint;
   debug images are optional.
5. **torch is optional**: `sam2plus.schemas` imports without it; the model
   needs the `[model]` extra (torch, torchvision, SAM2).

## Setup

```bash
nix develop   # runs `uv sync --extra model`: CUDA torch (cu128) and SAM2 built against it
```

Add or change dependencies with `uv add` / `uv remove` (or edit pyproject.toml);
the next `nix develop` (or `uv sync`) applies them. Don't use pip in this venv.
