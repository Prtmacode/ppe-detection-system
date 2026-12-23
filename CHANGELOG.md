
# Changelog
All notable changes to this project will be documented in this file.

The format follows Keep a Changelog principles.

## [Unreleased]

### Planned
- Add detailed PPE detection logging.
- Review helmet detection and person-to-PPE matching logic.
- Improve detection reliability under different lighting conditions.

## [0.1.0] - 2026-12-23

### Added
- Initial PPE Detection project repository.
- YOLOv8 model in PyTorch format (`best.pt`).
- YOLOv8 model exported to ONNX (`best.onnx`).
- Python inference application (`main.py`).
- ONNX Runtime integration.
- OpenCV camera input.
- PPE detection classes:
  - Person
  - Helmet
  - Vest
  - Glove
  - Eyeglasses
- PPE status classification: SAFE and VIOLATION.
- Laravel API integration for sending detection results.
- Git repository and initial GitHub backup.

### Security
- Added `.gitignore` to exclude virtual environments,
  temporary files, logs, datasets, and environment secrets.
