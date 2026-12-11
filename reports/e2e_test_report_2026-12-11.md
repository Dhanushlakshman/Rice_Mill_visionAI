# Rice Mill Vision AI: End-to-End, Stress and Chatbot Test Report

**Date:** 2026-12-11
**Build tested:** current project state (live upload, Overview upload and reset, simplified Full Demo controls)
**Environment:** Windows 11, conda `ai_gpu` (Python 3.10), RTX 3050 laptop (4 GB), FastAPI on port 8501

## 1. Verdict

| Area | Result |
|---|---|
| Unit tests | **50 / 50 passed** |
| Automated end-to-end suite | **135 / 139 checks passed**. The 4 others are explained below: 3 faults in the test, 1 limit of the test client. **No application defect was found.** |
| Workflow end to end (stitched video) | **Passed**: all 5 stages, live per-stage updates, results saved |
| Workflow end to end (separate clip per stage) | **Passed**: all 5 stages |
| Chatbot | **72 / 72 checks passed** |
| Stress | **Passed** for realistic load; see section 5 for the unthrottled limit |
| Server log | **0 tracebacks, 0 errors** across all runs |

## 2. What was tested and how

An automated driver started its own server and exercised the real application over HTTP, using the real demo video (63.2 s) and real stage clips. The driver, not mocks, ran every analysis. It also ran three focused stress probes. The driver always stopped its own server, deleted its test uploads, and left no server running.

## 3. Workflow end to end

### 3.1 Stitched video (upload â†’ analyze â†’ live dashboard)
- Reset gave an all-zero Overview (entries, bags, packages, actions, control health = 0).
- Upload of the 63.2 s MP4 was accepted. Six simultaneous identical uploads were de-duplicated into one stored file, with no temporary files left behind.
- The stages published one at a time (Entry â†’ Unloading â†’ Counter â†’ Loading â†’ Exit). The Overview and chatbot were already populated while later stages were still running.
- Final results of the stitched run:

| Item | Value |
|---|---|
| Entry plate | UP14EH101 (accepted) |
| Exit plate | GA03AV1095 |
| Paddy bag counter | 6 |
| Loading packages | 6 |
| Unloading | 11.45 s active, peak 8 workers, 3 estimated bags |
| Gate In / Gate Out | present and ordered (In before Out) |

- Overview values matched the run exactly: inbound = counter count, outbound = loading count, average unloading = stage value, 5/5 stages.
- Each of the five stages served its annotated video and evidence image. The run was saved and retrievable.

### 3.2 Separate clip per stage
Five clips uploaded, then analysis. All five stages completed in about 136 s. Input mode was recorded as `PER_STAGE_UPLOAD`, Gate In came before Gate Out, and the Overview picked up the newest run. Both runs appear in the saved history.

### 3.3 Reset and restore
Reset showed zeros. Restore brought back the original saved values (1 entry, 4 inbound bags, 6 outbound packages, 3 pending actions). Nothing is deleted at any point.

### 3.4 Input validation (13 checks, all passed)
Missing video (404); overlapping or out-of-range stage times (422); incomplete per-stage clips (422); clip outside the uploads folder (404); non-MP4 (415); missing filename (415); corrupt MP4 (422); empty body (rejected); oversize declared upload (413); chat message of 501 characters or empty (422); unknown stage (404). A filename such as `..%2F..%2Fevil.mp4` could not escape the uploads folder.

## 4. Chatbot (72 / 72 checks passed)

The chatbot is rule-based. It matches keywords to an intent and fills a template from the saved results and local records. It uses no LLM and calls no external service.

- **31 questions** were each checked for the correct intent, in two states: right after reset (empty) and after a real run. They covered greetings (including `hlo`, `vanakkam`, Tamil), status, bags, entry and exit plates, workers, loading, review, weight, sessions and confidence. They also covered typos (`vechicle`), upper case, Tamil words, and off-topic questions (correctly answered "unknown").
- **Zero state:** answers contained no stale plates from earlier runs. With nothing analysed, the entry plate reads "not detected".
- **Facts matched the run:** entry plate, exit plate, bag count, loaded packages and peak workers in the answers equalled the stage results.
- **Follow-up suggestion buttons:** every suggestion the bot offers is itself answerable.
- **Live:** during the run the bot already returned the entry plate after the first stage finished.
- **Stress:** 300 requests across 20 threads, including hostile text (script tags, SQL, control characters, emoji), gave no errors. The slowest reply was 140 ms and p95 was 133 ms. Hostile text was not echoed back.

## 5. Stress test

| Scenario | Result |
|---|---|
| 8 simultaneous "analyze" requests | **Exactly 1 started, 7 refused (409)**. The lock held. |
| Upload, reset or second analyze during a run | all refused with 409 |
| 24 threads, no pauses, for the whole run (about 54,600 requests) | successful responses: p50 99 ms, p95 170 ms, max 1.7 s. See the caveat below. |
| 30 browser-like users (keep-alive, 0.2 s pause), idle | **0 failures**, 137 req/s, p95 39 ms |
| Same 30 users **during a live analysis** | **0 failures**, 126 req/s, p95 112 ms |
| Unthrottled new connection per request, 30 s | 0 failures, 183 req/s |
| Server health after every phase | healthy |

**Caveat, now explained:** the 24-thread run opened a new connection for every request. After about 21,500 connections the test machine ran out of Windows ephemeral ports (`WinError 10048`, a limit of 16,384 ports). Those failures were counted as 21,533 "errors". I reproduced it in isolation, and it appears only after tens of thousands of cumulative connections. Browsers reuse connections, and the browser-like tests above had no failures. The server logged nothing and stayed healthy.

**Cost of extreme load:** the analysis took 243 s under the unthrottled flood, against 130â€“165 s without load. The entry stage is the most affected. Realistic traffic did not measurably slow it.

**Memory:** the server used about 360 MB at start, peaked at about 1.9 GB during analysis, and was at about 1.4 GB afterwards. The models stay loaded, so this is expected. It was not tested for a long-term leak.

## 6. The 4 checks that did not pass

| Check | Why it did not pass | Application defect? |
|---|---|---|
| "Saved-records view is default" | The dashboard was already in the zero demo view when testing began (a baseline was saved in `data/overview_view.json`). | No |
| "Restore brings back original values" | The start-of-test snapshot was taken in that zero view, so it recorded zeros. The restore itself returned the correct saved values. | No |
| "Stages published one at a time" | My check required six observed states, but five were seen. The first poll already caught entry running. The sequence observed (entry, then unloading, counter, loading and exit completing in order) is correct. | No |
| "Zero HTTP errors under load" | The test client ran out of Windows ports (see section 5). | No |

## 7. Observations and limits to be aware of

1. **Separate-clip results can differ from the stitched run.** The clips I used were re-encoded segments of the demo video. They gave entry plate `UP14E101` (accepted), exit plate `GA03AY195` (review required) and 5 loaded packages, compared with `UP14EH101`, `GA03AV1095` and 6 in the stitched run. Plate reading and counting are sensitive to re-encoding. Use original footage for per-stage clips.
2. **Accuracy limits are unchanged.** The plate detector was trained on 27 images and the generic OCR scored about 36% exact matches in the earlier evaluation. All counts and plates are vision estimates that need operator review, which is why control health stays at 0% in demo view.
3. **A stitched upload must be about 63 s or longer.** The stage times are now fixed at the standard demo layout. Shorter or different videos must use the separate-clip mode.
4. **One analysis at a time** by design. A second one waits (409) rather than queueing.
5. **Not tested here:** actual rendering and clicking in a browser. All checks ran against the HTTP API. Visual checks of the new upload area are still needed.
6. **No authentication.** This is acceptable for a local demo, but not for a deployed system.

## 8. Side effects of the testing

- Added two demo runs to `data/gate_events.db` and refreshed `reports/full_workflow/dashboard_run/`. Nothing was deleted.
- All test uploads were removed from `videos/uploads/`.
- The dashboard is back in the zero demo view it was in when testing began. "Show saved records" brings the old values back.

