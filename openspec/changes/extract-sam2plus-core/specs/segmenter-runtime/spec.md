# Spec Delta

## Purpose

Defines how sam2plus loads SAM2 and runs a request: explicit model inputs, no
hidden state or file output, and a core that works without torch installed.

## ADDED Requirements

### Requirement: Contracts and preprocessing work without torch

Request and result schemas, option resolution, parameter hashing, subpatching
and postprocessing SHALL be importable and usable without torch or SAM2
installed. Running SAM2 SHALL require the `[model]` extra; using it without the
extra SHALL fail with a message naming that extra.

#### Scenario: Torch-free consumer
- **WHEN** a process without torch builds and validates a request and computes its parameter hash
- **THEN** it succeeds

#### Scenario: Model without the extra
- **WHEN** a process without the `[model]` extra creates a segmenter
- **THEN** it fails with a message saying to install `sam2plus[model]`

### Requirement: A segmenter is built from explicit inputs

A segmenter SHALL be constructed from a model config name, a checkpoint file
path and a device; nothing SHALL be read from environment variables or fixed
paths. If the caller supplies the checkpoint's expected SHA-256, a mismatch
SHALL fail construction.

#### Scenario: Wrong checkpoint bytes
- **WHEN** a segmenter is created with an expected SHA-256 that does not match the file
- **THEN** construction fails and no model is loaded

#### Scenario: Two models in one process
- **WHEN** two segmenters are created with different checkpoints
- **THEN** each segments with its own model

### Requirement: Segmentation has no side effects

Running a request SHALL take an RGB image array and a request and return a
result, and SHALL NOT write files or keep state between calls beyond the loaded
model. Debug artifacts (windows, prompt overlays, raw masks) SHALL be produced
only through an optional caller-supplied hook.

#### Scenario: No files written
- **WHEN** a request runs without a debug hook
- **THEN** no files are created anywhere

#### Scenario: Debug hook receives artifacts
- **WHEN** a request runs with a debug hook
- **THEN** the hook is called with each prompt's window image and raw mask

### Requirement: SAM2 returns one mask per prompt

Each prompt SHALL be run through SAM2 with single-mask output, and that mask's
predicted quality score SHALL be the outcome's score.

#### Scenario: Single mask
- **WHEN** a box prompt is segmented
- **THEN** exactly one candidate mask is produced and its score is reported

### Requirement: Same inputs give the same masks

Given the same image, request, model files and device type, a segmenter SHALL
return identical masks and outcomes.

#### Scenario: Repeat run
- **WHEN** the same request is run twice on the same image with the same segmenter
- **THEN** the two results' masks, origins and statuses are identical
