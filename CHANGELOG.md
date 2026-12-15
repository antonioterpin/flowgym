# Changelog

This file tracks user-visible changes that downstream consumers or older
notebooks may need to be aware of.

## Unreleased

## 0.3.0 - 2026-12-15

### Fixed

- Declare `synthpix` as a runtime dependency so a base installation can
  import FlowGym and its public estimators.
- DIS image pyramids use anti-aliased linear downsampling to prevent
  unresolved particle texture from producing coarse-scale motion artifacts.
  Downsampling preserves channels and constant image intensity. (#105)

### Changed

- Updated locked estimator dependencies, including OpenCV 5.1, PyTorch 2.15,
  and pyoptflow 1.5, along with SciPy 1.17.1 and NumPy 2.4.6.
- Updated locked network and download dependencies to patched releases.
- Updated development and documentation tools. Removed obsolete OpenCV
  type-check suppressions and aligned the identity transform's docstring
  with the updated docstring checker.

## Earlier API migration

### Renamed: `model` → `estimator`

The estimator-facing public API has been renamed from "model" to
"estimator" across docs, CLI, configs, and examples.

Downstream consumers updating from prior versions should rename:

- `model_config` → `estimator_config`
- `model_path` → `estimator_path`
- `model` (local variable / print label) → `estimator`
- YAML filename `model.yaml` → `estimator.yaml`
- CLI flag `--model` → `--estimator`

The Python package is still imported as `flowgym`; only the user-facing
"model" vocabulary changed.
