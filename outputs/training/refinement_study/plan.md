# Refinement Study Implementation Plan

> Root uses executing-plans; independent camera selection and final code/result review.

**Goal:** Complete the authorized four-way refinement comparison with failures and evidence.
**Architecture:** Add azimuth.training.refinement_study. Reuse BodyModel, image loader,
detector, fitting and collision checks. Preserve existing behavior; masked contact
wrapper and explicit13-joint metrics exist only in the new study.
**Tech Stack:** Python, CPU PyTorch, MediaPipe0.10.33, NumPy/Pillow, headless Blender.
**Spec:** design.md.

## Global constraints
84 cases; six known poses; unchanged direct4600 checkpoint; no training or label
access during inference. Four branches share detections and raw initialization.
Run validation before locked fresh assessment. Keep failures in denominator.

## Tasks
- [x] Freeze metadata-only camera plan, image/source hashes and detector environment.
- [x] Write tests for13-joint metrics, frozen contact gates, failed-case denominators,
  and leakage/identity rejection; observe RED; implement module and observe GREEN.
- [x] Run24 validation cases, freeze unchanged configuration/validation conclusions;
  run48 fresh assessment and12 regression cases, retaining every result.
- [x] Review complete source/results independently, full installed test suite;
  render/save/reopen predeclared Blender demo and inspect all comparison panels.
- [x] Archive verified outputs/provenance and append README; checksum final artifacts.

## Interfaces and verification
camera_plan.json contains pose_ids, validation/assessment/regression camera_ids and
triplets, demo pose/camera tuple, provenance. Module consumes plan/project/dataset/
weights/output CLI; each role resumes only on exact identity and source hashes.
Tests in test_refinement_study.py import staged module or installed equivalent.
Existing unittest discover suite must remain green.

## Review focus
Do not mix12/13-joint means. Disable raised-foot contact without removing collision.
Report unavailable observations/fallback instead of selecting easy cases. Inputs
must not read reference labels. Do not report fresh-camera results as new-action
generalization. Validate original256x192 camera coordinates when network downsamples.
