# Spec Delta

## Purpose

Defines the cleanup applied to each SAM2 mask (component filtering, hole
filling, margins) so that the same options always give the same mask.

## ADDED Requirements

### Requirement: Postprocessing runs in a fixed order at fullframe resolution

Postprocessing SHALL run on each mask after it is mapped back to original
fullframe resolution, in this order: component filter, hole filling, margin.
The result SHALL then be clipped to the image and cropped tight.

#### Scenario: Margin follows hole filling
- **WHEN** both `fill_holes = true` and a non-zero margin are set
- **THEN** holes are filled first and the margin is applied to the filled mask

#### Scenario: Margin does not leave the image
- **WHEN** a margin would extend a mask past the image edge
- **THEN** the returned mask is clipped to the image

### Requirement: Small components can be dropped

`mask_size_threshold` (default 0) SHALL keep only connected components
(8-connected) whose area is at least that fraction of the largest component's
area. 0 SHALL keep every component and 1 SHALL keep only the largest. Negative values SHALL be
rejected.

#### Scenario: Keep only the largest
- **WHEN** a mask has components of 900, 400 and 20 px and `mask_size_threshold = 1`
- **THEN** only the 900 px component remains

#### Scenario: Keep components at least half the largest
- **WHEN** the same mask uses `mask_size_threshold = 0.4`
- **THEN** the 900 and 400 px components remain

### Requirement: Holes can be filled

When `fill_holes` is true (default false), every interior hole of every
component SHALL be filled.

#### Scenario: Ring becomes a disc
- **WHEN** a ring-shaped mask is postprocessed with `fill_holes = true`
- **THEN** the result has no interior background pixels

### Requirement: Margins grow masks with an explicit mode

`margin` (default 0) SHALL grow a mask outward on all sides by a radius set by
`margin_mode` (default `pixels`). `pixels` takes a non-negative integer radius.
`mask_area_fraction` and `box_area_fraction` take a non-negative fraction `f`
meaning fractional area growth. A margin of 0 SHALL leave the mask unchanged.

#### Scenario: Pixels must be an integer
- **WHEN** `margin_mode = "pixels"` and `margin = 2.5`
- **THEN** validation fails

#### Scenario: Zero margin is a no-op
- **WHEN** `margin = 0` in any mode
- **THEN** the mask is unchanged by the margin step

### Requirement: Fractional margins use the area-growth formulas

For `mask_area_fraction` the radius SHALL be `sqrt(A/pi) * (sqrt(1+f) - 1)`
with `A` the mask's area in pixels. For `box_area_fraction` it SHALL be
`((w+h)/2) * (sqrt(1+f) - 1) / 2` with `w`, `h` the mask's tight box. Both give
the same radius for a disc.

#### Scenario: Mask mode on a disc
- **WHEN** a disc of equivalent radius 100 px gets `margin = 0.21` with `mask_area_fraction`
- **THEN** the radius is 10 px

#### Scenario: Box mode agrees on a disc
- **WHEN** a disc with a 200×200 tight box gets `margin = 0.21` with `box_area_fraction`
- **THEN** the radius is 10 px

### Requirement: Fractional radii round half-up and are recorded

A fractional radius SHALL be rounded half-up to a whole number of pixels. Each
outcome SHALL record `margin`, `margin_mode` and the resolved radius in pixels.

#### Scenario: Half rounds up
- **WHEN** a fractional margin computes a radius of 2.5 px
- **THEN** a 3 px radius is applied and recorded

#### Scenario: Resolved radius is visible
- **WHEN** an outcome used `margin = 0.21` with `mask_area_fraction`
- **THEN** it records `margin = 0.21`, `margin_mode = "mask_area_fraction"` and the radius in pixels that was applied
