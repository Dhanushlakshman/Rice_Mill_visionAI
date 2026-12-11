# Rice Mill Vision AI

The project provides a read-only audit of the downloaded ANPR sources and a separate preparation pipeline. Original files remain unchanged; all organized and processed outputs are written under `D:\vehicle_data`.

## Run the audit

```powershell
py -3.10 scripts/inspect_dataset.py --config config/datasets.yaml
.venv\Scripts\python.exe scripts/prepare_dataset.py --config config/datasets.yaml
.venv\Scripts\python.exe -m unittest discover -s tests -v
```

Paths and verified source-pair mappings are configured in `config/datasets.yaml`. Audit artifacts are written to `reports/dataset_audit/` and source files are never modified.

## Architecture roadmap

```text
config/
  datasets.yaml
dataset/
  annotation_parser.py       # implemented: Pascal VOC variant + OCR attributes
  dataset_inventory.py       # implemented: recursive inventory, hashes, image checks
  dataset_validator.py       # implemented: pairs, dimensions, boxes, OCR labels, duplicates
  dataset_inspector.py       # implemented: orchestration and reports
  dataset_splitter.py        # implemented: deterministic group-aware splits
  dataset_converter.py       # implemented: organization, YOLO labels, OCR crops
detection/
  plate_detector.py          # implemented: YOLO wrapper + structured detections
preprocessing/
  plate_crop.py              # implemented: padded, boundary-safe crops
  image_enhancement.py       # implemented: resize, CLAHE, denoise, threshold
recognition/
  ocr_engine.py              # implemented: PaddleOCR recognition adapter
  plate_validator.py         # implemented: multiple Indian registration formats
  multi_frame_voting.py      # implemented: confidence-weighted track consensus
scripts/
  inspect_dataset.py         # implemented
  validate_dataset.py        # implemented
  prepare_dataset.py         # implemented
  run_anpr_image.py          # implemented: detector-to-validation smoke test
  evaluate_ocr.py            # implemented: labelled-crop OCR evaluation
tests/
  test_annotation_parser.py
  test_dataset_validator.py
```

The planned runtime pipeline is: video input -> vehicle detection -> tracking -> plate detection -> crop -> enhancement -> OCR -> Indian-format validation -> multi-frame voting -> final plate result. Components remain modular so Gate In and Gate Out streams can share recognition logic while producing separate visit events.

## Initial detector training

Training uses the existing `ai_gpu` conda environment because it already contains CUDA-enabled PyTorch. The project `.venv` remains responsible for dataset inspection and preparation.

```powershell
D:\conda\Scripts\conda.exe run -n ai_gpu python scripts/train_plate_detector.py --config config/training.yaml
```

The selected proof-of-concept model is registered at `models/plate_detector_v1_best.pt`; its metrics and SHA-256 are in `models/model_registry.json`. Full run artifacts are under `runs/detect/plate_detector_v1_refined/`. Future dataset versions should be prepared with the same manifest pipeline and trained as a new named run rather than overwriting this baseline.

## Run image ANPR inference

Inference runs in `ai_gpu`: YOLO uses the RTX GPU and PaddleOCR recognition uses
CPU to avoid competing for the laptop GPU's 4 GB VRAM. The first OCR run downloads
the configured open-source recognition model.

```powershell
D:\conda\Scripts\conda.exe run -n ai_gpu python -m pip install -r requirements-inference.txt
D:\conda\Scripts\conda.exe run -n ai_gpu python scripts/run_anpr_image.py path\to\gate-image.jpg --annotated-image reports\inference\gate-image.jpg --output-json reports\inference\gate-image.json
D:\conda\Scripts\conda.exe run -n ai_gpu python scripts/evaluate_ocr.py
```

The initial generic OCR baseline achieved 9/25 exact matches (36%) with a 33.8%
character error rate. It proves integration only; collect representative gate-camera
frames and plate labels before treating OCR output as an operational record.

## Run the Gate Video POC

All Python packages are consolidated in the root `requirements.txt`.

```powershell
cd D:\rice-mill-vision-ai
D:\conda\envs\ai_gpu\python.exe -m pip install -r requirements.txt
D:\conda\envs\ai_gpu\python.exe scripts\run_anpr_video.py
```

The default input is `videos/entry_video/short_video_plate_detection.mp4`. Results
are written under `reports/video_analysis/latest/` as an annotated video, JSON summary,
CSV observations and cropped evidence.

Start the local progress dashboard with:

```powershell
D:\conda\envs\ai_gpu\python.exe app.py
```

Then open `http://localhost:8501`.

For the complete Windows POC with one command, run:

```powershell
conda activate ai_gpu
cd D:\rice-mill-vision-ai
.\start_poc.cmd
```

This checks the configured `ai_gpu` environment, installs missing packages only
when necessary, opens the browser, and starts both the frontend and backend.

To analyze another entry recording from the dashboard:

1. Choose an `.mp4` file under **Upload a new entry video**.
2. Select **Upload MP4** and wait for the ready message.
3. Select **Analyze gate video**.

Uploads are validated as readable videos, limited to 500 MB, and stored in
`videos/uploads/`. Re-uploading the same file reuses its existing content-based
copy instead of consuming more disk space.

### Gate Entry Log review

Accepted vehicle tracks are stored in `data/gate_events.db` with a
`NEEDS_REVIEW` status. In the dashboard's **Gate Entry Log**, an operator can
open the evidence crop, confirm or correct the detected plate, or reject the
event. Corrections preserve the original OCR result for audit purposes. Running
the same analyzed video again updates the existing track event instead of
creating a duplicate.

## Combined Gate Entry and Paddy Unloading workflow

The POC treats Gate Entry and Paddy Unloading as stages of one vehicle journey:

```text
Gate video -> ANPR -> operator plate review -> Gate Entry event
                                                |
                                                v
Unloading video -> worker + motion analytics -> Unloading session
```

The unloading camera does not consistently show the number plate, so an
operator selects the relevant Gate Entry before starting unloading analysis.
This is more reliable than attempting to infer vehicle identity from the
supplied unloading views. A later production integration can replace the manual
link with a weighbridge ticket, RFID token, bay assignment, or multi-camera
tracking.

The unloading POC reports active unloading duration, activity ratio, visible
average and peak worker counts, vehicle presence, annotated video, evidence,
JSON and CSV. It deliberately does not claim exact sack counts because no
sack-specific annotated training data is available.

After analysis, select **Update KPI** in the Unloading Session Log to enter the
operator-verified actual bag count, optional expected invoice/challan count,
standard bag weight and notes. The dashboard then calculates:

- bags per minute and seconds per bag;
- total unloaded paddy weight;
- actual-versus-expected bag variance and completion percentage;
- bags per worker-hour using the vision-observed average worker count.

The hybrid approach keeps the time measurement automatic while avoiding a
fabricated vision bag count. Automatic sack counting requires labelled paddy-bag
images and a camera-specific counting line before it should replace the verified
operator tally.

For the POC, the analyzer also produces a clearly labelled **vision-estimated
bag count** from motion-cycle peaks inside a camera-specific counting zone. The
conveyor estimate is marked `MEDIUM` confidence and the manual-carry estimate is
marked `LOW` confidence. Both remain `REVIEW REQUIRED`; selecting **Verify
count** pre-fills the estimate so an operator can accept or correct it. The
verified value, not the estimate, drives the final productivity KPIs.

Run either sample directly with:

```powershell
D:\conda\envs\ai_gpu\python.exe scripts\run_paddy_unloading.py `
  videos\paddy_unloading\Rice_Unloading_mill.mp4 `
  --mode CONVEYOR
```

The same workflow is available in the dashboard under **Paddy Unloading**.

## Loading Bay vehicle workflow

The outbound **Loading Bay** page links one fixed-camera counting run to a
vehicle plate and dispatch order. It stores the expected, vision-estimated and
operator-verified counts, loading duration, packages per minute, seconds per
package, expected-versus-actual variance and optional total loaded weight.

The supplied `videos/loading_rice_bag/Loading_bags.mp4` clip contains cardboard
cartons rather than visible rice sacks. Its calibrated counting line detects six
separated package crossings. The result is intentionally labelled **package
count** and remains `NEEDS_REVIEW` until an operator verifies it. Actual rice-bag
production use requires rice-bag footage and a camera-specific trained model.

The earlier paddy-unloading conveyor counter remains available through its API
and defaults to `videos/counter_video/counter_video.mp4`. It can attach a
dedicated estimated count to an inward unloading session.

## Exit Gate and journey reconciliation

The **Exit Gate** page analyzes `videos/exit_video/exit_video.mp4`, stores exit
events separately from entry events and requires an operator to confirm or
correct the plate. An exact plate match links the exit to the latest entry and
loading session and calculates site dwell time. Unmatched or rejected exits are
kept visible for investigation. Reprocessing the same video is idempotent.

The supplied sample is a public-road 4K portrait clip containing multiple
vehicles, rather than a controlled rice-mill exit lane. The baseline accepts
`GA03AV1095` from two supporting OCR readings. It does not match the current
demo loading vehicle `TN01AB1234`, so it correctly remains an unmatched exit
after confirmation; the application does not fabricate a journey link.

## One-video customer demo workflow

The **Full Demo** page analyzes
`videos/final_video/Full_video.mp4` as one stitched presentation. The default,
editable stage boundaries are:

1. Gate Entry: 0.00–8.75 seconds;
2. Paddy Unloading: 8.75–20.25 seconds;
3. Paddy Bag Counter: 20.25–33.72 seconds;
4. Rice/Package Loading: 33.72–53.95 seconds;
5. Exit Gate: 53.95–63.23 seconds.

One button extracts the five segments, runs the existing specialist analyzers
sequentially, shows live stage progress, saves evidence videos and produces a
consolidated JSON report. Results are stored idempotently in the separate
`demo_workflow_runs` SQLite ledger. Because the stitched clips contain different
vehicles, this mode never writes a fabricated production journey relationship.

The dashboard includes persistent **Light** and **Dark** theme controls. The
choice is stored locally in the browser.

Full Demo shows **Gate In Time** in the Entry section and **Gate Out Time** in
the Exit section, both converted to India Standard Time. For stitched demo
videos these are demo-clock values (analysis start plus video-stage offset), not
original CCTV capture timestamps. New runs persist the analysis start clock;
older saved runs derive it from the recorded completion time and elapsed run
duration.

For the customer presentation, the top navigation is intentionally limited to
**Overview** and **Full Demo**. The Full Demo page expands the five MVP stages
below the combined video, including KPIs, annotated playback and key evidence.

The owner-focused Overview prioritizes six decision KPIs: vehicles currently
without a matched exit, inbound paddy count, outbound loaded packages, average
unloading time, loading speed and actions requiring review. It also visualizes
the recorded five-stage process, control-check completion, verified-versus-
estimated throughput and a separate latest-demo snapshot. Demo estimates are
never presented as verified production or as a material-balance calculation.

Loading Bay uses a sustained-clearance rearm rule to reduce duplicate carton
events. The stitched sample produces six review-required package crossings;
every crossing stores a timestamp, confidence score, configured travel
direction and evidence image.

Exit Gate uses a camera-specific lower rear-lane ROI and cross-track OCR
consensus. The stitched sample accepts rear plate `GA03AV1095` from two nearby
valid readings while rejecting detections outside the calibrated lane and plate
geometry. This is a transparent geometric rear-view filter, not a trained
front-versus-rear classifier; production deployment still requires calibration
against the customer's fixed exit camera.

The local dashboard is organized into six task-focused areas:

1. Overview;
2. Gate Entry;
3. Paddy Unloading;
4. Inward Receipt;
5. Loading Bay;
6. Exit Gate;
7. Owner Assistant.

The floating **Mill Owner Assistant** is available from the bottom-right corner
of both customer-facing pages. It answers operational questions about the
latest five-stage demo, vehicles, inbound counts, unloading time, workers,
weight, outbound loading, exit status and pending reviews. Its answers are
grounded in the saved demo result and local SQLite records; it does not use an
external paid API or invent figures that are absent from the workflow data.
The widget accepts natural operational wording and common spelling variations,
shows contextual follow-up questions after each answer, and includes a **Clear**
control to restart the conversation. Unsupported topics receive an honest scope
message instead of a fabricated answer.
Common greetings such as `hi`, `hlo`, `hello`, `hai`, `hey`, `vanakkam` and
time-of-day greetings return the welcome response.

The uploaded ConveyorVision reference is reviewed in
`reports/reference_conveyor_bag_counter_review.md`. Its BSD-licensed architecture
is useful, but the archive does not contain trained weights or a dataset and is
not directly runnable for paddy bags.

## Preparation behavior

1. Preserve the downloaded folders and record SHA-256 provenance for organized copies.
2. Apply EXIF orientation to derived images before using the XML coordinates.
3. Derive YOLO labels from validated Pascal VOC boxes and retain source-to-output manifests.
4. Keep all OCR crops from one source image in the same split.
5. Produce deterministic train/validation/test manifests and validate all derived artifacts.
6. Model training remains a separate, later action.

## Running from a fresh clone

Large or private files are deliberately **not** stored in Git: demo videos (`videos/`),
model weights (`models/*.pt`, `weights/`, `yolo11n.pt`), downloaded OCR models
(`models/paddleocr/`), training output (`runs/`), generated report media, and local
state (`data/`). To run the project on a new machine:

1. Use Python 3.10 with CUDA-enabled PyTorch and install `pip install -r requirements.txt`.
   `start_poc.ps1` points at `D:\conda\envs\ai_gpu\python.exe`; edit `$runtimePython` for your machine.
2. Install `ffmpeg` and make sure it is on `PATH` (used to cut and transcode stage videos).
3. Copy the trained plate detector to `models/plate_detector_v1_best.pt`
   (its SHA-256 is recorded in `models/model_registry.json`).
   `yolo11n.pt` and the PaddleOCR PP-OCRv5 model are downloaded automatically on first use.
4. Put your demo videos under `videos/` (for example `videos/final_video/Full_video.mp4`),
   or upload an MP4 from the dashboard.
5. Start the app with `python app.py` and open `http://127.0.0.1:8501`
   (or run `start_poc.cmd` on Windows).
6. Run the tests with `python -m unittest discover -s tests`.

Some configuration files (`config/inference.yaml`, `config/training.yaml`,
`models/model_registry.json`) contain Windows absolute paths such as `D:/...`; adjust them
for your machine.
