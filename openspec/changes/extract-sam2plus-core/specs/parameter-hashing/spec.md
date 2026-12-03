# Spec Delta

## Purpose

Defines a stable hash of a segmentation configuration, so that consumers can
tell whether two runs used the same settings regardless of how the options
were written.

## ADDED Requirements

### Requirement: The parameter hash covers resolved options only

The parameter hash SHALL be the lowercase hex SHA-256 of the RFC 8785 (JCS)
canonical JSON of a hash source holding a hash-format version and the fully
resolved options. It SHALL NOT include the image, the prompts, the checkpoint
file, file paths or the device; model identity is recorded separately in
provenance.

#### Scenario: Same options, different images
- **WHEN** two requests with identical options segment different images or prompts
- **THEN** their parameter hashes are equal

#### Scenario: Checkpoint is not hashed
- **WHEN** the same options run with two different checkpoint files
- **THEN** the parameter hashes are equal and the provenance checkpoint SHA-256 values differ

#### Scenario: Any option change changes the hash
- **WHEN** two requests differ only in `patch_size`
- **THEN** their parameter hashes differ

### Requirement: Key order and spelling do not affect the hash

Hash sources SHALL be serialized with JCS, so object key order, whitespace and
the order options were supplied in SHALL NOT change the hash. List order SHALL
be preserved because it is meaningful.

#### Scenario: Reordered keys
- **WHEN** two option sets contain the same values supplied in a different key order
- **THEN** their parameter hashes are equal

### Requirement: Equivalent options are normalized before hashing

Options SHALL be resolved to one canonical form before hashing: defaults filled,
`margin_mode` always present, `patch_size` as `[width, height]`,
`fullframe_resize` as either a scale or a `[width, height]` size, and
`padding_fill` as an RGB triple. Options that mean the same thing SHALL hash
the same.

#### Scenario: Integer patch size equals its pair
- **WHEN** one request sets `patch_size = 1024` and another `patch_size = [1024, 1024]`
- **THEN** their parameter hashes are equal

#### Scenario: Omitted default equals explicit default
- **WHEN** one request omits `margin` and another sets `margin = 0, margin_mode = "pixels"`
- **THEN** their parameter hashes are equal

### Requirement: Numeric type never carries meaning

Because JCS writes `5.0` as `5`, no option SHALL change meaning between an
integer and a float of the same value; units SHALL be stated by an explicit
mode field instead. NaN and infinite values SHALL be rejected.

#### Scenario: Integer and float margins hash alike
- **WHEN** one request has `margin = 0` and another `margin = 0.0`, both in `mask_area_fraction` mode
- **THEN** their parameter hashes are equal

#### Scenario: Non-finite values are rejected
- **WHEN** an option is NaN or infinite
- **THEN** validation fails before any hash is computed

### Requirement: The hash format is versioned

The hash source SHALL include a hash-format version that changes whenever the
canonical form changes, so hashes from different formats never collide.

#### Scenario: Format change
- **WHEN** a release changes how options are normalized for hashing
- **THEN** it bumps the hash-format version and identical options now hash differently from before
