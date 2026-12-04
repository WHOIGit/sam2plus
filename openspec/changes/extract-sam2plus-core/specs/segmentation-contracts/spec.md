# Spec Delta

## Purpose

Defines the typed request and result contracts of sam2plus: what a caller sends
for a batch of prompts on one fullframe and what it gets back per prompt.

## ADDED Requirements

### Requirement: Contracts are self-contained and strict

The request, result and option models SHALL be immutable and SHALL reject
unknown fields. They SHALL NOT depend on, or mention, any consumer's types
(Label Studio, ichthyoflow); consumers translate to and from them.

#### Scenario: Unknown option is rejected
- **WHEN** a request is built with an option key that is not defined, such as `dilate`
- **THEN** validation fails and names the unknown field

#### Scenario: Models are frozen
- **WHEN** code tries to change a field of a validated request or result
- **THEN** the change is refused

### Requirement: A request is one fullframe and a batch of prompts

A request SHALL carry one or more prompts and the segmentation options. Each
prompt SHALL have a box, or points with one label per point, or both. Boxes and
points SHALL be in original-fullframe pixel coordinates; boxes use inclusive
top-left and exclusive bottom-right edges. The image itself is passed alongside
the request, not inside it.

#### Scenario: Box prompt
- **WHEN** a prompt is `box = (x1, y1, x2, y2)` with `x2 > x1` and `y2 > y1`
- **THEN** it validates

#### Scenario: Degenerate box is rejected
- **WHEN** a prompt box has `x2 <= x1` or `y2 <= y1`
- **THEN** validation fails

#### Scenario: Points need matching labels
- **WHEN** a prompt has three points and two labels
- **THEN** validation fails

#### Scenario: Empty prompt is rejected
- **WHEN** a prompt has neither a box nor points
- **THEN** validation fails

#### Scenario: Empty batch is rejected
- **WHEN** a request has no prompts
- **THEN** validation fails

### Requirement: Options are fully resolved in the result

The result SHALL contain the options exactly as applied, with every default
filled in and every mode explicit, so the result alone states how its masks
were made.

#### Scenario: Defaults are written out
- **WHEN** a request omits the postprocess options
- **THEN** the result's resolved options contain `mask_size_threshold`, `fill_holes`, `margin` and `margin_mode` with their default values

### Requirement: Equivalent options resolve to one canonical form

Options SHALL be resolved to one canonical form: defaults filled,
`margin_mode` always present, `patch_size` as `[width, height]`,
`fullframe_resize` as either a scale or a `[width, height]` size, and
`padding_fill` as an RGB triple. Options that mean the same thing SHALL
resolve identically, so a consumer that hashes resolved options gets one value
for them. sam2plus SHALL NOT compute a parameter hash itself.

#### Scenario: Integer patch size equals its pair
- **WHEN** one request sets `patch_size = 1024` and another `patch_size = [1024, 1024]`
- **THEN** their resolved options are equal

#### Scenario: Omitted default equals explicit default
- **WHEN** one request omits `margin` and another sets `margin = 0, margin_mode = "pixels"`
- **THEN** their resolved options are equal

### Requirement: Numeric type never carries meaning

No option SHALL change meaning between an integer and a float of the same
value (canonical JSON writes `5.0` as `5`); units SHALL be stated by an
explicit mode field instead. NaN and infinite values SHALL be rejected.

#### Scenario: Integer and float margins are equal
- **WHEN** one request has `margin = 0` and another `margin = 0.0`, both in `mask_hwavg_fraction` mode
- **THEN** their resolved options serialize to the same canonical JSON

#### Scenario: Non-finite values are rejected
- **WHEN** an option is NaN or infinite
- **THEN** validation fails

### Requirement: Each prompt yields one outcome

The result SHALL contain exactly one outcome per prompt, in request order, each
naming its prompt index and a status of `ok`, `empty` or `failed`. An `ok`
outcome SHALL carry a mask and a score; `empty` and `failed` SHALL carry no
mask, and `failed` SHALL carry a reason. A failed prompt SHALL NOT fail the
other prompts.

#### Scenario: One bad prompt in a batch
- **WHEN** a batch has three prompts and the second lies entirely outside the image
- **THEN** outcomes 1 and 3 are `ok` and outcome 2 is `failed` with a reason

#### Scenario: Postprocessing removes everything
- **WHEN** SAM2 returns a mask that is empty after postprocessing
- **THEN** that prompt's outcome is `empty` with its score and no mask

### Requirement: Masks are tight crops with a fullframe origin

An `ok` outcome's mask SHALL be a 2-D boolean bitmap cropped tightly to its set
pixels (a set pixel on every edge), at original-fullframe resolution, with the
fullframe `(x, y)` of its top-left pixel. Masks SHALL NOT be returned as
full-size arrays.

#### Scenario: Mask placement
- **WHEN** an outcome has origin `(1003, 2002)` and a bitmap of shape `(40, 25)`
- **THEN** the mask covers fullframe columns 1003–1027 and rows 2002–2041, and its first and last rows and columns each contain a set pixel

### Requirement: Results carry provenance

A result SHALL record the sam2plus version, the SAM2 source commit (or null when
it cannot be determined from the installed package), the model config name, the
checkpoint filename and its SHA-256, and the device used.

#### Scenario: Provenance identifies the model file
- **WHEN** a result was produced with checkpoint `sam2.1_hiera_large.pt`
- **THEN** its provenance holds that filename and the SHA-256 of the file's bytes
