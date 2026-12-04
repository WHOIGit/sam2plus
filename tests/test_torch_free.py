"""Tests verifying torch-free import boundary (Task 1.2) and README contract examples (Task 2.3)."""

from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path


def test_core_modules_import_without_torch_or_sam2() -> None:
    code = """
import sys

class _BlockTorchAndSam2:
    def find_spec(self, fullname, path, target=None):
        top = fullname.split(".")[0]
        if top in {"torch", "torchvision", "sam2"}:
            raise ImportError(f"blocked import of {fullname}")
        return None

sys.meta_path.insert(0, _BlockTorchAndSam2())

import numpy as np
import sam2plus
import sam2plus.schemas
import sam2plus.options
import sam2plus.cropper
import sam2plus.postprocess

req = sam2plus.SegmentRequest(prompts=[sam2plus.Prompt(box=(10, 10, 50, 50))])
resolved = sam2plus.resolve_options(req.options)
assert resolved.subpatching.patch_size == (1024, 1024)
assert isinstance(sam2plus.canonical_options_json(resolved), bytes)

img = np.zeros((200, 200, 3), dtype=np.uint8)
cm = sam2plus.CropMapper(img, crop_size=128)
patch = cm.crop(box=(10, 10, 50, 50))
assert patch.shape == (128, 128, 3)

mask = np.zeros((40, 40), dtype=np.uint8)
mask[10:30, 10:30] = 1
tight, r = sam2plus.postprocess_region_mask(mask, (0, 0), (200, 200), resolved.postprocess)
assert tight is not None and r == 0
assert not ({"torch", "torchvision", "sam2"} & set(sys.modules))
"""
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert proc.returncode == 0, f"stderr:\n{proc.stderr}\nstdout:\n{proc.stdout}"


def test_readme_request_example_executes() -> None:
    readme = Path(__file__).resolve().parents[1] / "README.md"
    text = readme.read_text(encoding="utf-8")
    blocks = re.findall(r"```python\n(.*?)```", text, flags=re.DOTALL)
    assert blocks, "expected Python code blocks in README.md"
    # First block is the torch-free contract example.
    ns: dict = {}
    exec(blocks[0], ns)
    assert "req" in ns
