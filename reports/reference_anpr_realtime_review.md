# ANPR-RealTime Reference ZIP Review

Source reviewed without modification: `ANPR-RealTime-main.zip`.

## Useful ideas

- Clear separation of vision pipeline, API backend and frontend.
- FastAPI, SQLAlchemy and WebSockets provide a reasonable later production path.
- React dashboard demonstrates how camera cards, alerts and sightings can be shown.
- Video-file and RTSP-style ingestion are represented.
- Synthetic clips are useful for UI demonstrations when real footage is unavailable.

## Risks and mismatches

- The reference is a city-wide surveillance product, not a focused rice-mill Gate In/Gate Out POC.
- It detects generic vehicles with stock YOLO and assumes the lower part of each vehicle contains the plate. That is not a true plate-localization model and is sensitive to camera angle.
- It has no persistent plate tracking or de-duplication, so one vehicle can create many database sightings.
- OCR results are discarded unless a single frame already matches its regex; this prevents multi-frame recovery.
- City maps, blacklist alerts, Redis, PostgreSQL and eight simulated cameras add deadline risk without proving gate ANPR.
- Dependencies are split across backend and pipeline files, contrary to this project's one-file requirement.
- Paths, cities and simulated identities are hard-coded for the reference demo.
- No automated test suite appears in the archive.
- The README claims an MIT license, but no `LICENSE` file is present in the archive; code should not be copied into a commercial project until ownership/licensing is confirmed.

## Integration decision

Keep the ZIP as design reference only. Reuse the existing trained YOLO plate detector,
PaddleOCR adapter, Indian-format validator and tests in this project. For the deadline,
use a single Streamlit frontend and local JSON/CSV artifacts. FastAPI, a database,
WebSockets and a React operations portal can be added after the vision behavior is
validated on actual mill gate footage.
