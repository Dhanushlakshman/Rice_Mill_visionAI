# ConveyorVision Bag Counter reference review

## Source and license

- Archive: `ConveyorVision-Bag-Counter-main.zip`
- SHA-256: `43194B613018D4932755B7585D73F6F7AA029811DC0E59E66514227B0D6F956D`
- License: BSD 3-Clause, copyright 2023 Jagennath Hari
- Extracted unchanged under `reference/ConveyorVision-Bag-Counter-main/`

## What the reference does well

- Uses the correct production pattern: custom YOLO bag detection, ByteTrack
  identity tracking and a referee-line crossing counter.
- Keeps object detection separate from tracking and counting.
- Provides a permissive license suitable for architectural reference with
  attribution and license preservation.

## Limitations for direct integration

- The archive contains no trained weights or annotated cement-bag dataset.
- Video and model paths are hard-coded Linux paths.
- Counting line coordinates are hard-coded for a 4K camera.
- The code depends on older `supervision`, external `yolox` and `onemetric`
  APIs and has no pinned requirements.
- It opens a desktop OpenCV window and produces no web API, database record,
  auditable JSON/CSV output or operator verification workflow.
- The source domain is cement bags, not paddy bags.

## Product decision

The detection -> tracking -> line-crossing architecture is retained. The
reference code itself is not copied into the runtime. The current POC uses a
lightweight calibrated contrast-line counter for the supplied fixed camera and
exposes the same clean analyzer interface. A future custom paddy-bag YOLO model
can replace the detector while preserving the dashboard, database, evidence,
verification and inward-receipt workflow.
