"""Typed request, outcome, mask, provenance, and result schemas for ``sam2plus``.

Torch-free: imports only stdlib, pydantic, and numpy.
"""

from __future__ import annotations

from enum import StrEnum
from typing import Any, Literal

import numpy as np
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    field_validator,
    model_validator,
)

from sam2plus.options import MarginMode, SegmentOptions, _check_strict_int


class OutcomeStatus(StrEnum):
    """Per-prompt segmentation outcome status."""

    OK = "ok"
    EMPTY = "empty"
    FAILED = "failed"


class Prompt(BaseModel):
    """One prompt in original-fullframe pixel coordinates.

    Boxes use top-left-inclusive, bottom-right-exclusive edges ``(x1, y1, x2, y2)``.
    Points are ``(x, y)`` pairs paired 1-to-1 with ``point_labels`` (1=foreground, 0=background).
    """

    model_config = ConfigDict(frozen=True, extra="forbid", allow_inf_nan=False)

    box: tuple[int, int, int, int] | None = None
    points: tuple[tuple[int, int], ...] | None = None
    point_labels: tuple[Literal[0, 1], ...] | None = None

    @field_validator("box", mode="before")
    @classmethod
    def _val_box(cls, value: Any) -> tuple[int, int, int, int] | None:
        if value is None:
            return None
        if not isinstance(value, (list, tuple)) or len(value) != 4:
            raise ValueError("box must be a 4-tuple (x1, y1, x2, y2)")
        coords = tuple(_check_strict_int(v, "box coordinate") for v in value)
        x1, y1, x2, y2 = coords
        if x2 <= x1 or y2 <= y1:
            raise ValueError(f"box must have positive width and height, got {coords}")
        return coords

    @field_validator("points", mode="before")
    @classmethod
    def _val_points(cls, value: Any) -> tuple[tuple[int, int], ...] | None:
        if value is None:
            return None
        if not isinstance(value, (list, tuple)):
            raise ValueError("points must be a sequence of (x, y) pairs")
        out: list[tuple[int, int]] = []
        for pt in value:
            if not isinstance(pt, (list, tuple)) or len(pt) != 2:
                raise ValueError(f"each point must be a (x, y) pair, got {pt!r}")
            out.append((_check_strict_int(pt[0], "point x"), _check_strict_int(pt[1], "point y")))
        return tuple(out)

    @field_validator("point_labels", mode="before")
    @classmethod
    def _val_point_labels(cls, value: Any) -> tuple[Literal[0, 1], ...] | None:
        if value is None:
            return None
        if not isinstance(value, (list, tuple)):
            raise ValueError("point_labels must be a sequence of 0 or 1")
        out: list[Literal[0, 1]] = []
        for lbl in value:
            v = _check_strict_int(lbl, "point_label")
            if v not in (0, 1):
                raise ValueError(f"point_label must be 0 or 1, got {v!r}")
            out.append(v)  # type: ignore[arg-type]
        return tuple(out)

    @model_validator(mode="after")
    def _val_prompt_contents(self) -> "Prompt":
        has_box = self.box is not None
        has_points = self.points is not None and len(self.points) > 0
        if self.points is not None and len(self.points) == 0:
            raise ValueError("points must be non-empty when provided")
        if not has_box and not has_points:
            raise ValueError("prompt must provide a box, points, or both")
        if has_points:
            if self.point_labels is None or len(self.point_labels) != len(self.points):
                raise ValueError("point_labels must be provided with one label per point")
        elif self.point_labels is not None:
            raise ValueError("point_labels cannot be provided without points")
        return self


class SegmentRequest(BaseModel):
    """Batch segmentation request for one fullframe and one or more prompts."""

    model_config = ConfigDict(frozen=True, extra="forbid", allow_inf_nan=False)

    prompts: tuple[Prompt, ...] = Field(min_length=1)
    options: SegmentOptions = Field(default_factory=SegmentOptions)


class TightMask(BaseModel):
    """Tightly cropped 2-D boolean mask with its fullframe top-left ``(x, y)`` origin.

    ``bitmap`` is excluded from JSON serialization; use :meth:`SegmentResult.to_json_dict`
    for metadata-only export.
    """

    model_config = ConfigDict(frozen=True, extra="forbid", arbitrary_types_allowed=True)

    origin: tuple[int, int]
    bitmap: np.ndarray = Field(exclude=True)

    @field_validator("origin", mode="before")
    @classmethod
    def _val_origin(cls, value: Any) -> tuple[int, int]:
        if not isinstance(value, (list, tuple)) or len(value) != 2:
            raise ValueError("origin must be a (x, y) pair")
        x = _check_strict_int(value[0], "origin x")
        y = _check_strict_int(value[1], "origin y")
        if x < 0 or y < 0:
            raise ValueError(f"origin coordinates must be non-negative, got {(x, y)}")
        return (x, y)

    @model_validator(mode="after")
    def _val_tight_bitmap(self) -> "TightMask":
        arr = self.bitmap
        if not isinstance(arr, np.ndarray):
            raise ValueError("bitmap must be a numpy ndarray")
        if arr.ndim != 2:
            raise ValueError(f"bitmap must be 2-D, got shape {arr.shape}")
        if arr.dtype != np.bool_:
            raise ValueError(f"bitmap must have dtype bool, got {arr.dtype}")
        if arr.shape[0] == 0 or arr.shape[1] == 0:
            raise ValueError("bitmap must be non-empty")
        if not (arr[0, :].any() and arr[-1, :].any() and arr[:, 0].any() and arr[:, -1].any()):
            raise ValueError("bitmap must be tightly cropped (a set pixel on every edge)")
        frozen = arr.copy()
        frozen.flags.writeable = False
        object.__setattr__(self, "bitmap", frozen)
        return self

    @property
    def height(self) -> int:
        return int(self.bitmap.shape[0])

    @property
    def width(self) -> int:
        return int(self.bitmap.shape[1])

    @property
    def shape(self) -> tuple[int, int]:
        return (self.height, self.width)

    @property
    def area_px(self) -> int:
        return int(np.count_nonzero(self.bitmap))

    @property
    def bbox(self) -> tuple[int, int, int, int]:
        x, y = self.origin
        return (x, y, x + self.width, y + self.height)

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, TightMask):
            return NotImplemented
        return self.origin == other.origin and np.array_equal(self.bitmap, other.bitmap)


class PromptOutcome(BaseModel):
    """Per-prompt segmentation outcome."""

    model_config = ConfigDict(frozen=True, extra="forbid", allow_inf_nan=False)

    prompt_index: int = Field(ge=0)
    status: OutcomeStatus
    mask: TightMask | None = None
    score: float | None = None
    reason: str | None = None
    used_subpatch: bool = False
    window_offset: tuple[int, int] | None = None
    window_size: tuple[int, int] | None = None
    margin: int | float = 0
    margin_mode: MarginMode = MarginMode.PIXELS
    resolved_margin_px: int | None = Field(default=None, ge=0)

    @model_validator(mode="after")
    def _val_status_fields(self) -> "PromptOutcome":
        if self.status is OutcomeStatus.OK:
            if self.mask is None:
                raise ValueError("ok outcome must include a mask")
            if self.score is None:
                raise ValueError("ok outcome must include a score")
            if self.reason is not None:
                raise ValueError("ok outcome must not set reason")
            if self.resolved_margin_px is None:
                raise ValueError("ok outcome must record resolved_margin_px")
        elif self.status is OutcomeStatus.EMPTY:
            if self.mask is not None:
                raise ValueError("empty outcome must not carry a mask")
            if self.score is None:
                raise ValueError("empty outcome must include a score")
            if self.reason is not None:
                raise ValueError("empty outcome must not set reason")
        elif self.status is OutcomeStatus.FAILED:
            if self.mask is not None:
                raise ValueError("failed outcome must not carry a mask")
            if not self.reason:
                raise ValueError("failed outcome must include a non-empty reason")
        return self


class SegmentProvenance(BaseModel):
    """Model, checkpoint, version, and device provenance for a segmentation run."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    sam2plus_version: str = Field(min_length=1)
    sam2_commit: str | None = None
    model_config_name: str = Field(min_length=1)
    checkpoint_name: str = Field(min_length=1)
    checkpoint_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    device: str = Field(min_length=1)


class SegmentResult(BaseModel):
    """Complete result of running a :class:`SegmentRequest` on one fullframe."""

    model_config = ConfigDict(frozen=True, extra="forbid", allow_inf_nan=False)

    image_size: tuple[int, int]  # (width, height) of original fullframe
    options: SegmentOptions
    outcomes: tuple[PromptOutcome, ...]
    provenance: SegmentProvenance

    def to_json_dict(self) -> dict[str, Any]:
        """Return JSON-serializable metadata for the result (bitmaps excluded)."""
        return self.model_dump(mode="json")
