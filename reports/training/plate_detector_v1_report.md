# Plate Detector V1 Training Report

## Outcome

The initial YOLO11n proof-of-concept detector was trained on the RTX 3050 Laptop GPU. The selected checkpoint is `models/plate_detector_v1_best.pt`.

| Run | Trainable backbone | Test precision | Test recall | Test mAP50 | Test mAP50-95 |
|---|---|---:|---:|---:|---:|
| Frozen baseline | No | 0.077 | 0.250 | 0.028 | 0.008 |
| Refined V1 | Yes | 0.736 | 0.707 | 0.719 | 0.423 |

The refined run is registered as V1. It trained for 75 epochs at 640-pixel input with batch size 4 and used less than 1 GB of reported training GPU memory.

## Critical limitation

These metrics come from only four test images and must not be interpreted as production accuracy. The model is suitable for integration and camera-data collection tests, not operational gate decisions.

## Next dataset version

1. Add new images and annotations to a new source dataset without modifying V1.
2. Run the same inspection and preparation pipeline.
3. Keep source-image, vehicle, and video-session groups in only one split.
4. Create a new training run name such as `plate_detector_v2`; never overwrite V1.
5. Compare both models on a larger fixed gate-camera test set before promoting V2.
