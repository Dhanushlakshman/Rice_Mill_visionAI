# ANPR Inference Integration Report

## Completed scope

- Structured YOLO number-plate detections.
- Boundary-safe plate cropping with configurable padding.
- Color, contrast-enhanced grayscale, and adaptive-threshold OCR variants.
- PaddleOCR 3.8 text recognition with models cached on D:.
- Standard Indian state/UT, Bharat-series, and diplomatic format validation.
- Confidence-weighted multi-frame voting separated by track ID.
- End-to-end image inference with JSON and annotated-image outputs.
- OCR evaluation against the prepared labelled crop manifest.

## Verification

- Unit tests: 16 passed.
- Detector: CUDA-enabled PyTorch remains available on the RTX 3050.
- OCR: PaddlePaddle 3.3.1 CPU runtime initialized successfully.
- Smoke test: detector, crop, enhancement, OCR, validation, JSON output, and
  annotated output all completed on `plate_00002.jpg`.

## Measured limitations

The labelled OCR set has only 25 crops. The generic PP-OCRv5 mobile recognizer
produced 9 exact matches (36%) and a character error rate of 33.8%. The detector
box in the smoke test was visually correct, but the OCR reading was incorrect and
was correctly rejected by the Indian-format validator.

This stage is suitable for collecting gate-camera evidence and building the next
dataset. It is not accurate enough to make unattended gate or billing decisions.

## Next acceptance input

Provide representative Gate In and Gate Out video from the intended camera angle.
Label clear plate observations and group frames by vehicle/video session. Those
samples are required to measure multi-frame accuracy, tune camera placement, and
prepare detector/OCR version 2 without overwriting version 1.
