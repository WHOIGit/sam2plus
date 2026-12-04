"""Frozen, strict, canonical segmentation option models for ``sam2plus``.

Every option resolves to one canonical representation so equivalent spellings
(e.g. ``patch_size=1024`` vs ``[1024, 1024]``, ``margin=0`` vs ``0.0``,
``padding_fill="black"`` vs ``[0, 0, 0]``) serialize to identical RFC 8785
canonical JSON. ``sam2plus`` does not compute parameter hashes itself.
"""

from __future__ import annotations

import math
from enum import StrEnum
from typing import Any, Literal

import rfc8785
from PIL import ImageColor
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    StrictBool,
    field_validator,
    model_validator,
)


class MarginMode(StrEnum):
    """Explicit unit/mode for mask margin dilation."""

    PIXELS = "pixels"
    MASK_HWAVG_FRACTION = "mask_hwavg_fraction"
    BOX_HWAVG_FRACTION = "box_hwavg_fraction"


def _check_finite_number(value: Any, name: str) -> int | float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a number, not {type(value).__name__}")
    if not math.isfinite(value):
        raise ValueError(f"{name} must be finite, got {value!r}")
    return value


def _check_strict_int(value: Any, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{name} must be an integer, not {type(value).__name__}")
    return value


def _normalize_padding_fill(value: Any) -> tuple[int, int, int]:
    if isinstance(value, str):
        try:
            rgb = ImageColor.getrgb(value)
        except ValueError as exc:
            raise ValueError(f"padding_fill color {value!r} is invalid: {exc}") from exc
        return (int(rgb[0]), int(rgb[1]), int(rgb[2]))
    if isinstance(value, (list, tuple)) and len(value) == 3:
        channels = tuple(_check_strict_int(c, "padding_fill channel") for c in value)
        if any(c < 0 or c > 255 for c in channels):
            raise ValueError(f"padding_fill RGB channels must be in 0..255, got {channels}")
        return channels
    raise ValueError("padding_fill must be a color name/hex string or an RGB triple [r, g, b]")


def _normalize_patch_size(value: Any) -> tuple[int, int]:
    if isinstance(value, bool):
        raise ValueError("patch_size must be a positive integer or [width, height]")
    if isinstance(value, int):
        if value <= 0:
            raise ValueError("patch_size must be positive")
        return (value, value)
    if isinstance(value, (list, tuple)) and len(value) == 2:
        w = _check_strict_int(value[0], "patch_size[0]")
        h = _check_strict_int(value[1], "patch_size[1]")
        if w <= 0 or h <= 0:
            raise ValueError("patch_size values must be positive")
        return (w, h)
    raise ValueError("patch_size must be a positive integer or [width, height]")


def _normalize_fullframe_resize(value: Any) -> float | tuple[int, int] | None:
    if value is None:
        return None
    if isinstance(value, bool):
        raise ValueError("fullframe_resize must be a float scale in (0, 1], positive int, or [width, height]")
    if isinstance(value, float):
        if not math.isfinite(value) or value <= 0.0 or value > 1.0:
            raise ValueError("fullframe_resize float scale must be finite and in (0, 1]")
        return value
    if isinstance(value, int):
        if value <= 0:
            raise ValueError("fullframe_resize integer size must be positive")
        return (value, value)
    if isinstance(value, (list, tuple)) and len(value) == 2:
        w = _check_strict_int(value[0], "fullframe_resize[0]")
        h = _check_strict_int(value[1], "fullframe_resize[1]")
        if w <= 0 or h <= 0:
            raise ValueError("fullframe_resize [width, height] must be positive")
        return (w, h)
    raise ValueError("fullframe_resize must be a float scale in (0, 1], positive int, or [width, height]")


class SubpatchingOptions(BaseModel):
    """Canonical subpatching options (frozen, extra keys forbidden)."""

    model_config = ConfigDict(frozen=True, extra="forbid", allow_inf_nan=False)

    patch_size: tuple[int, int] = (1024, 1024)
    mode: Literal["default", "padding"] = "default"
    padding_fill: tuple[int, int, int] = (0, 0, 0)
    allow_oversize: StrictBool = True
    oversize_padding: float = 0.05

    @field_validator("patch_size", mode="before")
    @classmethod
    def _val_patch_size(cls, value: Any) -> tuple[int, int]:
        return _normalize_patch_size(value)

    @field_validator("padding_fill", mode="before")
    @classmethod
    def _val_padding_fill(cls, value: Any) -> tuple[int, int, int]:
        return _normalize_padding_fill(value)

    @field_validator("oversize_padding", mode="before")
    @classmethod
    def _val_oversize_padding(cls, value: Any) -> float:
        num = _check_finite_number(value, "oversize_padding")
        if num < 0:
            raise ValueError("oversize_padding must be non-negative")
        return float(num)


class PostprocessOptions(BaseModel):
    """Canonical postprocessing options (frozen, extra keys forbidden)."""

    model_config = ConfigDict(frozen=True, extra="forbid", allow_inf_nan=False)

    mask_size_threshold: float = 0.0
    fill_holes: StrictBool = False
    margin: int | float = 0
    margin_mode: MarginMode = MarginMode.PIXELS

    @field_validator("mask_size_threshold", mode="before")
    @classmethod
    def _val_threshold(cls, value: Any) -> float:
        num = _check_finite_number(value, "mask_size_threshold")
        if num < 0:
            raise ValueError("mask_size_threshold must be non-negative")
        return float(num)

    @field_validator("margin", mode="before")
    @classmethod
    def _val_margin_raw(cls, value: Any) -> int | float:
        num = _check_finite_number(value, "margin")
        if num < 0:
            raise ValueError("margin must be non-negative")
        return num

    @model_validator(mode="after")
    def _normalize_margin(self) -> "PostprocessOptions":
        if self.margin_mode is MarginMode.PIXELS:
            if float(self.margin) != int(self.margin):
                raise ValueError(
                    f"pixels margin_mode requires an integer margin, got {self.margin!r}"
                )
            object.__setattr__(self, "margin", int(self.margin))
        else:
            # Canonicalize integral floats/ints identically (RFC 8785 writes 0.0 and 0 as 0).
            val = float(self.margin)
            object.__setattr__(self, "margin", int(val) if val.is_integer() else val)
        return self


class SegmentOptions(BaseModel):
    """Complete resolved segmentation options for a request/result."""

    model_config = ConfigDict(frozen=True, extra="forbid", allow_inf_nan=False)

    fullframe_resize: float | tuple[int, int] | None = None
    subpatching: SubpatchingOptions | None = Field(default_factory=SubpatchingOptions)
    postprocess: PostprocessOptions = Field(default_factory=PostprocessOptions)

    @field_validator("fullframe_resize", mode="before")
    @classmethod
    def _val_fullframe_resize(cls, value: Any) -> float | tuple[int, int] | None:
        return _normalize_fullframe_resize(value)


def resolve_options(options: SegmentOptions | dict[str, Any] | None = None) -> SegmentOptions:
    """Resolve user-supplied options into one canonical :class:`SegmentOptions`."""
    if options is None:
        return SegmentOptions()
    if isinstance(options, SegmentOptions):
        return options
    return SegmentOptions.model_validate(options)


def canonical_options_json(options: SegmentOptions | dict[str, Any] | None = None) -> bytes:
    """Serialize resolved options to RFC 8785 canonical JSON bytes."""
    resolved = resolve_options(options)
    return rfc8785.dumps(resolved.model_dump(mode="json"))
