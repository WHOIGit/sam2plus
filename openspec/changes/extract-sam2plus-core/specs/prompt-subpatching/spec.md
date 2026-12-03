# Spec Delta

## Purpose

Defines how sam2plus gives SAM2 a window of the fullframe around each prompt,
so large images keep detail and context, and how masks return to fullframe
coordinates.

## ADDED Requirements

### Requirement: Each prompt is segmented in a window around it

When subpatching is enabled, each prompt SHALL be segmented in a window of
`patch_size` (one integer, or width and height; default 1024) centred on the
prompt's extent: the box, or the bounding extent of its points. Prompt
coordinates SHALL be shifted into the window and the mask shifted back.

#### Scenario: Window is centred on a box
- **WHEN** a 2000×1500 image is segmented with patch size 1024 and box `(900, 650, 1100, 850)` in `default` mode
- **THEN** the window is 1024×1024 at offset `(488, 238)`

#### Scenario: Point prompts use their extent
- **WHEN** the prompt is the points `(900, 650)` and `(1100, 850)` instead of that box
- **THEN** the window is the same

#### Scenario: Masks return to fullframe coordinates
- **WHEN** a mask is found at window position `(10, 20)` in a window at offset `(488, 238)`
- **THEN** its fullframe position is `(498, 258)`

### Requirement: Image edges are handled by mode

In `default` mode the window SHALL be shifted to lie inside the image. In
`padding` mode the window SHALL stay centred and the part outside the image
SHALL be filled with `padding_fill`. If the image is smaller than the window in
either dimension, `default` mode SHALL behave as `padding` mode.

#### Scenario: Default mode clamps at the edge
- **WHEN** a box near the right edge is segmented in `default` mode
- **THEN** the window's right edge equals the image's right edge

#### Scenario: Padding mode keeps the prompt centred
- **WHEN** the same box is segmented in `padding` mode
- **THEN** the window is centred on the box and its out-of-image area is filled with the padding colour, and the mask contains no pixels outside the image

### Requirement: Oversized prompts grow the window

When a prompt's extent exceeds `patch_size` and `allow_oversize` is true, the
window SHALL become a square whose side is the prompt's longer side times
`1 + oversize_padding` (default 0.05), rounded down to an even integer. When
`allow_oversize` is false, that prompt SHALL fail with a reason.

#### Scenario: Large box grows the window
- **WHEN** a 1200×800 box is segmented with patch size 1024 and oversize padding 0.05
- **THEN** the window is 1260×1260

#### Scenario: Oversize disallowed
- **WHEN** the same box is segmented with `allow_oversize = false`
- **THEN** that prompt's outcome is `failed` and other prompts are unaffected

### Requirement: Prompts too large for the image fall back to the full frame

When the grown window would be larger than the image's shorter side, that
prompt SHALL be segmented on the whole (possibly downscaled) frame instead, and
the outcome SHALL record that no window was used.

#### Scenario: Fallback is recorded
- **WHEN** a prompt needs a 1600 px window on a 1500 px tall image
- **THEN** it is segmented on the full frame and its outcome says so

### Requirement: The fullframe may be downscaled first

An optional `fullframe_resize` SHALL downscale the image before windowing: a
float scale in (0, 1], an integer square size, or a width and height. Prompts
SHALL be scaled with the image and masks scaled back to original resolution
before postprocessing. Upscaling SHALL be rejected.

#### Scenario: Half-scale working image
- **WHEN** a 4000×3000 image is segmented with `fullframe_resize = 0.5`
- **THEN** SAM2 sees a 2000×1500 image and the returned mask is at 4000×3000 resolution

#### Scenario: Upscaling is refused
- **WHEN** `fullframe_resize` asks for 5000×5000 on a 4000×3000 image
- **THEN** the request fails validation for that image
