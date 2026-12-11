const $ = (id) => document.getElementById(id);
const fixed = (value, digits = 2) => Number(value ?? 0).toFixed(digits);
let polling = null;
let unloadingPolling = null;
let loadingBayPolling = null;
let exitGatePolling = null;
let fullWorkflowPolling = null;
let lastWorkflowSignature = "";
const workflowUploads = {stitched: null, stages: {}};
const workflowStages = ["entry", "unloading", "counter", "loading", "exit"];

function applyTheme(theme) {
  const selected = theme === "light" ? "light" : "dark";
  document.body.dataset.theme = selected;
  localStorage.setItem("riceMillTheme", selected);
  $("themeToggle").textContent = selected === "light" ? "☾ Dark" : "☀ Light";
}

function updateSystemClock() {
  const now = new Date();
  $("systemClock").querySelector("strong").textContent = now.toLocaleString("en-IN", {
    timeZone: "Asia/Kolkata",
    day: "2-digit",
    month: "short",
    year: "numeric",
    hour: "2-digit",
    minute: "2-digit",
    second: "2-digit",
    hour12: true,
  });
}

function showPage(page) {
  document.querySelectorAll(".mvp-page").forEach((section) =>
    section.classList.toggle("active", section.id === `page-${page}`)
  );
  document.querySelectorAll(".nav-item").forEach((button) =>
    button.classList.toggle("active", button.dataset.page === page)
  );
  window.scrollTo({top: 0, behavior: "smooth"});
  if (page === "overview") loadOverview();
  if (page === "inward") loadInwardReceipts();
  if (page === "exit") loadExitEvents();
  if (page === "full-workflow") loadFullWorkflowRuns();
}

function metric(label, value) {
  return `<div class="metric"><span>${label}</span><strong>${value}</strong></div>`;
}

function esc(value) {
  const element = document.createElement("div");
  element.textContent = String(value ?? "");
  return element.innerHTML;
}

async function responseDetail(response, fallback) {
  try {
    const body = await response.json();
    return body.detail || fallback;
  } catch {
    return fallback;
  }
}

async function getStatus() {
  return (await fetch("/api/status")).json();
}

function setStatus(status) {
  const badge = $("systemStatus");
  badge.textContent = status.toUpperCase();
  badge.className = `status-pill ${status}`;
}

function renderResults(summary) {
  const processing = summary.processing;
  const video = summary.video;
  $("metrics").innerHTML = [
    metric("Video frames", video.total_frames),
    metric("Frames analyzed", processing.processed_frames),
    metric("Candidates", processing.candidate_detections),
    metric("OCR readings", processing.ocr_observations),
    metric("Valid readings", processing.valid_observations),
    metric("Accepted plates", processing.accepted_plates.length),
  ].join("");

  $("vehicleRows").innerHTML = (summary.vehicles || []).map((row) =>
    `<tr><td>#${row.track_id}</td><td><strong>${esc(row.final_plate)}</strong></td>` +
    `<td><span class="tag ${row.accepted ? "ok" : "review"}">${row.accepted ? "ACCEPTED" : "REVIEW"}</span></td>` +
    `<td>${row.vote_count}</td><td>${fixed(row.mean_ocr_confidence, 3)}</td>` +
    `<td>${fixed(row.first_seen_seconds, 1)}s–${fixed(row.last_seen_seconds, 1)}s</td></tr>`
  ).join("") || `<tr><td colspan="6">No plate tracks produced.</td></tr>`;

  $("observationRows").innerHTML = (summary.observations || []).map((row) =>
    `<tr><td>${row.frame}</td><td>${fixed(row.timestamp_seconds)}s</td><td>#${row.track_id}</td>` +
    `<td>${esc(row.ocr_text)}</td><td><strong>${esc(row.normalized_text)}</strong></td>` +
    `<td>${fixed(row.ocr_confidence, 3)}</td><td><span class="tag ${row.valid_indian_plate ? "ok" : "review"}">` +
    `${row.valid_indian_plate ? "YES" : "NO"}</span></td></tr>`
  ).join("") || `<tr><td colspan="7">No OCR evidence produced.</td></tr>`;

  $("resultsSection").classList.remove("hidden");
  $("outputPlaceholder").classList.add("hidden");
  const output = $("outputVideo");
  output.src = `/media/output?t=${Date.now()}`;
  output.classList.remove("hidden");
  output.load();
  loadGateEvents();
}

async function loadGateEvents() {
  const response = await fetch("/api/gate-events");
  const events = await response.json();
  const journeySelect = $("unloadingGateEvent");
  if (journeySelect) {
    const selected = journeySelect.value;
    journeySelect.innerHTML = `<option value="">Select Gate Entry (required)</option>` + events
      .filter((event) => event.review_status !== "REJECTED")
      .map((event) => `<option value="${event.id}">#${event.id} · ${esc(event.display_plate)} · ${esc(event.review_status.replaceAll("_", " "))}</option>`)
      .join("");
    journeySelect.value = selected;
  }
  $("gateEventRows").innerHTML = events.map((event) => {
    const statusClass = event.review_status === "CONFIRMED" ? "ok" :
      event.review_status === "REJECTED" ? "rejected" : "review";
    const time = new Date(event.event_time_utc).toLocaleString();
    return `<tr><td>#${event.id}</td><td>${esc(time)}<br><small>Video ${fixed(event.video_time_seconds)}s</small></td>` +
      `<td>${esc(event.detected_plate)}</td><td><strong>${esc(event.display_plate)}</strong></td>` +
      `<td>${fixed(event.confidence, 3)}</td><td><span class="tag ${statusClass}">` +
      `${esc(event.review_status.replaceAll("_", " "))}</span></td>` +
      `<td><a class="evidence-link" target="_blank" href="/api/gate-events/${event.id}/evidence">View crop</a></td>` +
      `<td><button class="mini-button" onclick="reviewEvent(${event.id},'CONFIRMED','${esc(event.display_plate)}')">Confirm / correct</button>` +
      `<button class="mini-button reject" onclick="reviewEvent(${event.id},'REJECTED','')">Reject</button></td></tr>`;
  }).join("") || `<tr><td colspan="8">No gate entries recorded yet.</td></tr>`;
}

async function reviewEvent(id, status, currentPlate) {
  let corrected = null;
  if (status === "CONFIRMED") {
    corrected = prompt("Confirm or correct the Indian registration number:", currentPlate);
    if (corrected === null) return;
  }
  const response = await fetch(`/api/gate-events/${id}`, {
    method: "PATCH",
    headers: {"Content-Type": "application/json"},
    body: JSON.stringify({review_status: status, corrected_plate: corrected}),
  });
  if (!response.ok) {
    alert(await responseDetail(response, "Review update failed"));
    return;
  }
  loadGateEvents();
}

async function uploadSelectedVideo() {
  const file = $("videoFile").files[0];
  const message = $("uploadStatus");
  if (!file) {
    message.textContent = "Choose an MP4 file first.";
    message.className = "error";
    return;
  }
  if (!file.name.toLowerCase().endsWith(".mp4")) {
    message.textContent = "Only MP4 entry videos are supported.";
    message.className = "error";
    return;
  }

  $("uploadButton").disabled = true;
  $("runButton").disabled = true;
  message.textContent = `Uploading ${file.name}…`;
  message.className = "";
  try {
    const response = await fetch("/api/videos/upload", {
      method: "POST",
      headers: {
        "Content-Type": file.type || "video/mp4",
        "X-File-Name": encodeURIComponent(file.name),
      },
      body: file,
    });
    if (!response.ok) throw new Error(await responseDetail(response, "Upload failed"));
    const uploaded = await response.json();
    $("videoPath").value = uploaded.video_path;
    $("inputVideo").src = `/media/input?t=${Date.now()}`;
    $("inputVideo").load();
    $("resultsSection").classList.add("hidden");
    $("outputVideo").classList.add("hidden");
    $("outputPlaceholder").classList.remove("hidden");
    message.textContent = `${uploaded.filename} uploaded. Ready to analyze.`;
    message.className = "success";
  } catch (error) {
    message.textContent = error.message;
    message.className = "error";
  } finally {
    $("uploadButton").disabled = false;
    $("runButton").disabled = false;
  }
}

async function pollStatus() {
  const state = await getStatus();
  setStatus(state.status);
  $("progressPanel").classList.toggle("hidden", state.status === "idle");
  $("progressBar").style.width = `${Math.round(state.progress * 100)}%`;
  $("progressPercent").textContent = `${Math.round(state.progress * 100)}%`;
  $("progressMessage").textContent = state.message;
  $("errorMessage").textContent = state.error || "";
  if (state.status === "completed" && state.summary) {
    clearInterval(polling);
    polling = null;
    $("runButton").disabled = false;
    renderResults(state.summary);
  }
  if (state.status === "failed") {
    clearInterval(polling);
    polling = null;
    $("runButton").disabled = false;
  }
}

function renderUnloadingResults(summary) {
  $("unloadingMetrics").innerHTML = [
    metric("Unloading", summary.activity.unloading_detected ? "DETECTED" : "NOT DETECTED"),
    metric("Active duration", `${fixed(summary.activity.active_duration_seconds, 1)}s`),
    metric("Activity ratio", `${fixed(summary.activity.active_ratio * 100, 1)}%`),
    metric("Peak workers", summary.workforce.peak_workers),
    metric("Average workers", fixed(summary.workforce.average_workers, 1)),
    metric("Estimated bags", `${summary.bag_count.vision_estimated_count} (${summary.bag_count.confidence_label})`),
    metric("Mode", esc(summary.unloading_mode)),
  ].join("");
  $("unloadingResults").classList.remove("hidden");
  const output = $("unloadingOutputVideo");
  output.src = `/media/unloading/output?t=${Date.now()}`;
  output.load();
  loadUnloadingSessions();
}

async function loadUnloadingSessions() {
  const response = await fetch("/api/unloading/sessions");
  const sessions = await response.json();
  $("unloadingSessionRows").innerHTML = sessions.map((session) => {
    const recordedTime = new Date(session.created_at_utc).toLocaleString("en-IN", {timeZone: "Asia/Kolkata"});
    const bagCount = session.actual_bag_count === null
      ? (session.vision_estimated_bag_count === null
        ? "Pending verification"
        : `${session.vision_estimated_bag_count} estimated (${session.bag_count_confidence})`)
      : `${session.actual_bag_count}${session.expected_bag_count === null ? "" : ` / ${session.expected_bag_count} expected`}`;
    const rate = session.bags_per_minute === null ? "—" :
      `${fixed(session.bags_per_minute, 2)} bags/min<br><small>${fixed(session.seconds_per_bag, 2)} sec/bag` +
      `${session.bags_per_worker_hour === null ? "" : ` · ${fixed(session.bags_per_worker_hour, 1)} bags/worker-hour`}</small>`;
    const weight = session.total_paddy_weight_kg === null ? "—" :
      `${fixed(session.total_paddy_weight_kg, 1)} kg`;
    return (
    `<tr><td>#${session.id}</td><td>${esc(recordedTime)} IST</td><td>${session.gate_event_id ? `#${session.gate_event_id}` : "UNLINKED"}</td>` +
    `<td><strong>${esc(session.display_plate)}</strong></td><td>${esc(session.unloading_mode)}</td>` +
    `<td>${fixed(session.active_duration_seconds, 1)}s</td>` +
    `<td>${bagCount}<br><small>${esc(session.count_method || "VISION ESTIMATE · REVIEW REQUIRED")}</small></td>` +
    `<td>${rate}</td><td>${weight}</td>` +
    `<td>Peak ${session.peak_workers}<br><small>Avg ${fixed(session.average_workers, 1)}</small></td>` +
    `<td><button class="mini-button" onclick="editUnloadingKpis(${session.id},${session.actual_bag_count ?? session.vision_estimated_bag_count ?? "null"},${session.expected_bag_count ?? "null"},${session.bag_weight_kg ?? "null"})">Verify count</button></td></tr>`
    );
  }).join("") || `<tr><td colspan="11">No unloading sessions recorded yet.</td></tr>`;
}

async function editUnloadingKpis(sessionId, currentActual, currentExpected, currentWeight) {
  const actualText = prompt("Actual paddy bags unloaded:", currentActual ?? "");
  if (actualText === null) return;
  const actual = Number(actualText);
  if (!Number.isInteger(actual) || actual < 0) {
    alert("Actual bag count must be a whole number of zero or more.");
    return;
  }
  const expectedText = prompt("Expected bags from invoice/challan (optional):", currentExpected ?? "");
  if (expectedText === null) return;
  const weightText = prompt("Standard weight per bag in kg (optional):", currentWeight ?? "");
  if (weightText === null) return;
  const notes = prompt("Operator notes (optional):", "");
  if (notes === null) return;
  const expected = expectedText.trim() === "" ? null : Number(expectedText);
  const weight = weightText.trim() === "" ? null : Number(weightText);
  if (expected !== null && (!Number.isInteger(expected) || expected < 0)) {
    alert("Expected bag count must be a whole number of zero or more.");
    return;
  }
  if (weight !== null && (!(weight > 0))) {
    alert("Bag weight must be greater than zero.");
    return;
  }
  const response = await fetch(`/api/unloading/sessions/${sessionId}/kpis`, {
    method: "PATCH",
    headers: {"Content-Type": "application/json"},
    body: JSON.stringify({
      actual_bag_count: actual,
      expected_bag_count: expected,
      bag_weight_kg: weight,
      notes: notes.trim() || null,
    }),
  });
  if (!response.ok) {
    alert(await responseDetail(response, "Could not update unloading KPIs"));
    return;
  }
  loadUnloadingSessions();
}

async function pollUnloadingStatus() {
  const state = await (await fetch("/api/unloading/status")).json();
  $("unloadingProgress").classList.toggle("hidden", state.status === "idle");
  $("unloadingProgressBar").style.width = `${Math.round(state.progress * 100)}%`;
  $("unloadingProgressPercent").textContent = `${Math.round(state.progress * 100)}%`;
  $("unloadingProgressMessage").textContent = state.message;
  $("unloadingError").textContent = state.error || "";
  if (state.status === "completed" && state.summary) {
    clearInterval(unloadingPolling);
    unloadingPolling = null;
    $("unloadingRunButton").disabled = false;
    $("runButton").disabled = false;
    renderUnloadingResults(state.summary);
  }
  if (state.status === "failed") {
    clearInterval(unloadingPolling);
    unloadingPolling = null;
    $("unloadingRunButton").disabled = false;
    $("runButton").disabled = false;
  }
}

async function loadOverview() {
  const data = await (await fetch("/api/overview")).json();
  const inboundCount = data.verified_bags || data.estimated_bags_pending_review;
  const outboundCount = data.verified_loaded_packages || data.estimated_loaded_packages;
  const demoView = data.view?.mode === "DEMO";
  const banner = $("overviewViewBanner");
  banner.classList.toggle("hidden", !demoView);
  if (demoView) {
    const since = new Date(data.view.baseline_utc).toLocaleTimeString("en-IN", {timeZone: "Asia/Kolkata", hour: "2-digit", minute: "2-digit", hour12: true}).toUpperCase();
    banner.innerHTML = `<span><b>DEMO VIEW</b> · reset at ${esc(since)} IST. Only videos analysed since then are counted; earlier saved records are hidden, not deleted.</span><button id="overviewRestoreButton" class="secondary-button">Show saved records</button>`;
    $("overviewRestoreButton").addEventListener("click", () => changeOverviewView("restore"));
  }
  const zeroOr = (hasData, text) => (hasData ? text : demoView ? "0" : "—");
  const kpi = (icon, label, value, unit, foot, style = "") =>
    `<article class="owner-kpi ${style}"><div class="owner-kpi-icon">${icon}</div>` +
    `<span class="owner-kpi-label">${esc(label)}</span><div class="owner-kpi-value"><strong>${esc(value)}</strong>` +
    `${unit ? `<small>${esc(unit)}</small>` : ""}</div><small class="owner-kpi-foot">${esc(foot)}</small></article>`;

  $("overviewMetrics").innerHTML = [
    kpi("VEH", "Open vehicle journeys", data.vehicles_on_site, "", `${data.gate_entries} entries · ${data.matched_exits} matched exits`, "info"),
    kpi("IN", "Inbound paddy", inboundCount, "bags", data.verified_bags ? "Operator verified" : "Vision estimate · review required", data.verified_bags ? "" : "alert"),
    kpi("OUT", "Loaded output", outboundCount, "packages", data.verified_loaded_packages ? "Operator verified" : "Vision estimate · review required", data.verified_loaded_packages ? "" : "alert"),
    kpi("TIME", "Average unloading", zeroOr(data.unloading_sessions, fixed(data.average_unloading_seconds, 1)), data.unloading_sessions || demoView ? "sec" : "", `${data.unloading_sessions} recorded session${data.unloading_sessions === 1 ? "" : "s"}`, "purple"),
    kpi("RATE", "Loading speed", zeroOr(data.average_loading_packages_per_minute != null, fixed(data.average_loading_packages_per_minute, 1)), data.average_loading_packages_per_minute != null || demoView ? "pkg/min" : "", data.average_loading_packages_per_minute == null ? "Waiting for loading data" : "Vision-derived operating rate", "info"),
    kpi("ACT", "Action required", data.pending_actions, "items", data.pending_actions ? "Review before final KPI approval" : "All controls complete", data.pending_actions ? "alert" : ""),
  ].join("");

  $("overviewProcessFlow").innerHTML = (data.process_flow || []).map((stage, index) =>
    `<article class="owner-flow-step"><b>${stage.value}</b><span title="${esc(stage.label)}">${esc(stage.label)}</span>` +
    `<small>Stage ${index + 1} · recorded</small></article>`
  ).join("") || `<div class="owner-empty">No operational records yet.</div>`;

  const checks = data.control_checks || [];
  const checkRows = checks.map((check) => {
    const percent = check.total ? Math.round(check.complete * 100 / check.total) : 100;
    const result = check.total ? `${check.complete}/${check.total}` : "No records";
    return `<div class="owner-check"><div class="owner-check-label"><span>${esc(check.label)}</span><b>${result}</b></div>` +
      `<div class="owner-check-track"><i class="${percent < 100 ? "pending" : ""}" style="width:${percent}%"></i></div></div>`;
  }).join("");
  $("overviewControlHealth").innerHTML =
    `<div class="owner-control-layout"><div class="owner-donut" style="--value:${data.control_completion_percent}">` +
    `<div><strong>${fixed(data.control_completion_percent, 0)}%</strong><small>controlled</small></div></div>` +
    `<div class="owner-checks">${checkRows}</div></div>` +
    `<div class="owner-action-line"><b>${data.pending_actions}</b><span>${data.pending_actions ? "items need verification or journey matching" : "No pending owner actions"}</span></div>`;

  const maxCount = Math.max(data.verified_bags, data.estimated_bags_pending_review, data.verified_loaded_packages, data.estimated_loaded_packages, 1);
  const bar = (value, label, estimated = false) => {
    const height = value ? Math.max(8, Math.round(value * 64 / maxCount)) : 3;
    return `<div class="owner-bar ${estimated ? "estimate" : ""}"><i style="height:${height}px" title="${value} ${esc(label)}"></i><small>${value}<br>${esc(label)}</small></div>`;
  };
  $("overviewThroughput").innerHTML =
    `<div class="owner-throughput"><article class="owner-throughput-group"><header><span>Inbound paddy</span><b>${inboundCount} bags</b></header>` +
    `<div class="owner-bar-stack">${bar(data.verified_bags, "verified")}${bar(data.estimated_bags_pending_review, "estimated", true)}</div>` +
    `<p class="owner-throughput-note">Verified weight: ${fixed(data.verified_paddy_weight_kg, 1)} kg</p></article>` +
    `<article class="owner-throughput-group"><header><span>Outbound loading</span><b>${outboundCount} packages</b></header>` +
    `<div class="owner-bar-stack">${bar(data.verified_loaded_packages, "verified")}${bar(data.estimated_loaded_packages, "estimated", true)}</div>` +
    `<p class="owner-throughput-note">Counts are packages in the supplied loading footage.</p></article></div>` +
    `<p class="owner-throughput-note">Inbound bags and outbound packages are different measures; this chart is operational visibility, not a material-balance calculation.</p>`;

  const demo = data.latest_demo || {};
  if (!demo.available) {
    $("overviewDemoSnapshot").innerHTML = `<div class="owner-empty">${demoView ? "Upload a video above to fill in the five stages." : "Run the Full Demo to create the five-stage owner snapshot."}</div>`;
    return;
  }
  // Stages still queued or running during a live run show a placeholder, not "Review".
  const waiting = (name) => ["PENDING", "RUNNING"].includes(demo.stage_status?.[name]);
  const waitingText = (name) => demo.stage_status?.[name] === "RUNNING" ? "Analyzing…" : "Waiting…";
  const demoStages = [
    ["Entry", waiting("entry") ? waitingText("entry") : demo.entry_plate || "Review", "ANPR"],
    ["Unloading", waiting("unloading") ? waitingText("unloading") : `${fixed(demo.unloading_seconds, 1)} sec`, waiting("unloading") ? "—" : `Peak ${demo.peak_workers || 0} workers`],
    ["Paddy count", waiting("counter") ? waitingText("counter") : demo.paddy_count ?? "—", waiting("counter") ? "—" : demo.paddy_confidence || "Review"],
    ["Loading", waiting("loading") ? waitingText("loading") : demo.loading_count ?? "—", waiting("loading") ? "—" : `${demo.loading_label || "Package"} · ${demo.loading_confidence || "Review"}`],
    ["Exit", waiting("exit") ? waitingText("exit") : demo.exit_plate || "Review", "Rear-lane ANPR"],
  ];
  $("overviewDemoSnapshot").innerHTML = `<div class="owner-demo-stage-grid">${demoStages.map((stage) =>
    `<article class="owner-demo-stage"><span>${esc(stage[0])}</span><strong title="${esc(stage[1])}">${esc(stage[1])}</strong><small>${esc(stage[2])}</small></article>`
  ).join("")}</div>` +
  `<div class="owner-action-line"><b>${demo.completed_stages}/5</b><span>demo stages completed${demo.requires_operator_verification ? " · vision counts require review" : ""}</span></div>`;
}

function renderLoadingResults(summary) {
  const eventWindow = summary.counting?.event_window_seconds;
  $("loadingMetrics").innerHTML = [
    metric("Packages counted", summary.counted_bags),
    metric("Confidence", summary.confidence_label),
    metric("Count events", summary.events.length),
    metric("Video duration", `${fixed(summary.video.duration_seconds, 1)}s`),
    metric("Active count window", eventWindow == null ? "—" : `${fixed(eventWindow, 1)}s`),
    metric("Processing", `${fixed(summary.processing_seconds, 1)}s`),
    metric("Review", summary.requires_operator_verification ? "REQUIRED" : "VERIFIED"),
  ].join("");
  $("loadingResults").classList.remove("hidden");
  const output = $("loadingOutputVideo");
  output.src = `/media/loading-bay/output?t=${Date.now()}`;
  output.load();
  loadLoadingSessions();
  loadOverview();
}

async function loadLoadingSessions() {
  const response = await fetch("/api/loading-bay/sessions");
  const sessions = await response.json();
  $("loadingSessionRows").innerHTML = sessions.map((session) => {
    const time = new Date(session.created_at_utc).toLocaleString("en-IN", {timeZone: "Asia/Kolkata"});
    const count = `${session.display_count} ${session.count_is_verified ? "verified" : "estimated"}`;
    const variance = session.count_variance == null ? "" :
      `<br><small>Variance ${session.count_variance > 0 ? "+" : ""}${session.count_variance}</small>`;
    const speed = session.packages_per_minute == null ? "—" :
      `${fixed(session.packages_per_minute, 2)} pkg/min<br><small>${fixed(session.seconds_per_package, 2)} sec/pkg</small>`;
    const weight = session.total_loaded_weight_kg == null ? "—" : `${fixed(session.total_loaded_weight_kg, 1)} kg`;
    const statusClass = session.review_status === "VERIFIED" ? "ok" : "review";
    return `<tr><td>#${session.id}</td><td>${esc(time)} IST</td><td><strong>${esc(session.vehicle_plate)}</strong></td>` +
      `<td>${esc(session.dispatch_order)}</td><td>${esc(session.product_name)}</td>` +
      `<td>${session.expected_package_count ?? "—"}</td><td>${count}${variance}</td>` +
      `<td>${speed}</td><td>${weight}</td><td><span class="tag ${statusClass}">${esc(session.review_status.replaceAll("_", " "))}</span></td>` +
      `<td><button class="mini-button" onclick="verifyLoadingSession(${session.id},${session.display_count})">Verify count</button></td></tr>`;
  }).join("") || `<tr><td colspan="11">No loading sessions recorded yet.</td></tr>`;
}

async function verifyLoadingSession(sessionId, currentCount) {
  const countText = prompt("Verified packages loaded into this vehicle:", currentCount);
  if (countText === null) return;
  const count = Number(countText);
  if (!Number.isInteger(count) || count < 0) {
    alert("Verified count must be a whole number of zero or more.");
    return;
  }
  const notes = prompt("Verification notes (optional):", "");
  if (notes === null) return;
  const response = await fetch(`/api/loading-bay/sessions/${sessionId}/verify`, {
    method: "PATCH",
    headers: {"Content-Type": "application/json"},
    body: JSON.stringify({verified_count: count, notes: notes.trim() || null}),
  });
  if (!response.ok) {
    alert(await responseDetail(response, "Could not verify the loading count"));
    return;
  }
  loadLoadingSessions();
  loadOverview();
}

async function pollLoadingStatus() {
  const state = await (await fetch("/api/loading-bay/status")).json();
  $("loadingProgress").classList.toggle("hidden", state.status === "idle");
  $("loadingProgressBar").style.width = `${Math.round(state.progress * 100)}%`;
  $("loadingProgressPercent").textContent = `${Math.round(state.progress * 100)}%`;
  $("loadingProgressMessage").textContent = state.message;
  $("loadingError").textContent = state.error || "";
  if (state.status === "completed" && state.summary) {
    clearInterval(loadingBayPolling);
    loadingBayPolling = null;
    $("loadingRunButton").disabled = false;
    renderLoadingResults(state.summary);
  }
  if (state.status === "failed") {
    clearInterval(loadingBayPolling);
    loadingBayPolling = null;
    $("loadingRunButton").disabled = false;
  }
}

function formatDuration(seconds) {
  if (seconds == null) return "—";
  const total = Math.round(Number(seconds));
  const hours = Math.floor(total / 3600);
  const minutes = Math.floor((total % 3600) / 60);
  const remaining = total % 60;
  return hours > 0 ? `${hours}h ${minutes}m` : `${minutes}m ${remaining}s`;
}

function renderExitResults(summary) {
  $("exitMetrics").innerHTML = [
    metric("Video frames", summary.video.total_frames),
    metric("Frames analyzed", summary.processing.processed_frames),
    metric("Plate candidates", summary.processing.candidate_detections),
    metric("Valid readings", summary.processing.valid_observations),
    metric("Accepted exits", summary.processing.accepted_plates.length),
    metric("Processing", `${fixed(summary.processing.elapsed_seconds, 1)}s`),
  ].join("");
  $("exitResults").classList.remove("hidden");
  const output = $("exitOutputVideo");
  output.src = `/media/exit-gate/output?t=${Date.now()}`;
  output.load();
  loadExitEvents();
  loadOverview();
}

async function loadExitEvents() {
  const response = await fetch("/api/exit-gate/events");
  const events = await response.json();
  $("exitEventRows").innerHTML = events.map((event) => {
    const time = new Date(event.event_time_utc).toLocaleString("en-IN", {timeZone: "Asia/Kolkata"});
    const statusClass = event.match_status === "MATCHED" ? "ok" :
      event.match_status === "REJECTED" ? "rejected" : "review";
    const entry = event.matched_entry_event_id ? `#${event.matched_entry_event_id}` : "—";
    const loading = event.matched_loading_session_id ? `#${event.matched_loading_session_id}` : "—";
    return `<tr><td>#${event.id}</td><td>${esc(time)} IST<br><small>Video ${fixed(event.video_time_seconds, 2)}s</small></td>` +
      `<td>${esc(event.detected_plate)}</td><td><strong>${esc(event.display_plate)}</strong></td>` +
      `<td>${fixed(event.confidence, 3)}</td><td>${entry}</td><td>${loading}</td>` +
      `<td>${formatDuration(event.dwell_seconds)}</td><td><span class="tag ${statusClass}">${esc(event.match_status.replaceAll("_", " "))}</span></td>` +
      `<td><a class="evidence-link" target="_blank" href="/api/gate-events/${event.id}/evidence">Evidence</a>` +
      `<button class="mini-button" onclick="reviewExitEvent(${event.id},'CONFIRMED','${esc(event.display_plate)}')">Confirm / correct</button>` +
      `<button class="mini-button reject" onclick="reviewExitEvent(${event.id},'REJECTED','')">Reject</button></td></tr>`;
  }).join("") || `<tr><td colspan="10">No exit events recorded yet.</td></tr>`;
}

async function reviewExitEvent(eventId, status, currentPlate) {
  let corrected = null;
  let notes = null;
  if (status === "CONFIRMED") {
    corrected = prompt("Confirm or correct the exiting vehicle registration:", currentPlate);
    if (corrected === null) return;
    notes = prompt("Security/operator notes (optional):", "");
    if (notes === null) return;
  }
  const response = await fetch(`/api/exit-gate/events/${eventId}`, {
    method: "PATCH",
    headers: {"Content-Type": "application/json"},
    body: JSON.stringify({review_status: status, corrected_plate: corrected, notes: notes || null}),
  });
  if (!response.ok) {
    alert(await responseDetail(response, "Could not review the exit event"));
    return;
  }
  loadExitEvents();
  loadOverview();
}

async function pollExitStatus() {
  const state = await (await fetch("/api/exit-gate/status")).json();
  $("exitProgress").classList.toggle("hidden", state.status === "idle");
  $("exitProgressBar").style.width = `${Math.round(state.progress * 100)}%`;
  $("exitProgressPercent").textContent = `${Math.round(state.progress * 100)}%`;
  $("exitProgressMessage").textContent = state.message;
  $("exitError").textContent = state.error || "";
  if (state.status === "completed" && state.summary) {
    clearInterval(exitGatePolling);
    exitGatePolling = null;
    $("exitRunButton").disabled = false;
    renderExitResults(state.summary);
  }
  if (state.status === "failed") {
    clearInterval(exitGatePolling);
    exitGatePolling = null;
    $("exitRunButton").disabled = false;
  }
}

function updateWorkflowTimeline(activeStage = null, finalStages = null, summary = null) {
  const activeIndex = workflowStages.indexOf(activeStage);
  workflowStages.forEach((name, index) => {
    const element = $(`workflowStage-${name}`);
    let status = "WAITING";
    if (finalStages?.[name]) status = finalStages[name].status === "PENDING" ? "WAITING" : finalStages[name].status;
    else if (activeIndex >= 0 && index < activeIndex) status = "COMPLETED";
    else if (name === activeStage) status = "RUNNING";
    element.dataset.status = status;
    let statusText = status.replaceAll("_", " ");
    if (summary && ["entry", "exit"].includes(name) && finalStages?.[name] && status === "COMPLETED") {
      const time = formatWorkflowClockShort(workflowGateTime(summary, name));
      statusText += ` · ${name === "entry" ? "IN" : "OUT"} ${time}`;
    }
    element.querySelector("small").textContent = statusText;
  });
}

function workflowStageDescription(name, stage) {
  const values = stage.metrics || {};
  if (stage.status === "FAILED") return esc(stage.error || "Stage failed");
  if (name === "entry" || name === "exit") {
    const primary = values.primary_plate;
    const status = values.primary_plate_status === "ACCEPTED" ? "accepted" : "review required";
    return primary ? `Primary plate: ${esc(primary)} · ${status}` : "No readable plate · review evidence";
  }
  if (name === "unloading") {
    return `${fixed(values.active_duration_seconds, 1)}s active · ${values.estimated_bags ?? 0} estimated bags · peak ${values.peak_workers ?? 0} workers`;
  }
  return `${values.count ?? 0} ${esc((values.object_label || "bags").toLowerCase())} · ${esc(values.confidence || "review")} confidence`;
}

function detailKpi(label, value) {
  return `<div class="workflow-detail-kpi"><span>${esc(label)}</span><strong>${esc(value)}</strong></div>`;
}

function formatWorkflowClock(value) {
  if (!value) return "Unavailable";
  const parsed = new Date(value);
  if (Number.isNaN(parsed.getTime())) return "Unavailable";
  const formatted = parsed.toLocaleString("en-IN", {
    timeZone: "Asia/Kolkata",
    day: "2-digit",
    month: "short",
    year: "numeric",
    hour: "2-digit",
    minute: "2-digit",
    second: "2-digit",
    hour12: true,
  }).replace(/\b(am|pm)\b/gi, (value) => value.toUpperCase());
  return `${formatted} IST`;
}

function formatWorkflowClockShort(value) {
  if (!value) return "Unavailable";
  const parsed = new Date(value);
  if (Number.isNaN(parsed.getTime())) return "Unavailable";
  return `${parsed.toLocaleTimeString("en-IN", {
    timeZone: "Asia/Kolkata",
    hour: "2-digit",
    minute: "2-digit",
    second: "2-digit",
    hour12: true,
  }).replace(/\b(am|pm)\b/gi, (item) => item.toUpperCase())} IST`;
}

function workflowGateTime(summary, stageName) {
  const direct = stageName === "entry" ? summary.demo_gate_in_time_utc : summary.demo_gate_out_time_utc;
  if (direct) return direct;
  const stage = summary.stages?.[stageName] || {};
  if (stage.demo_event_time_utc) return stage.demo_event_time_utc;
  let started = summary.started_at_utc ? new Date(summary.started_at_utc) : null;
  if ((!started || Number.isNaN(started.getTime())) && summary.created_at_utc) {
    started = new Date(new Date(summary.created_at_utc).getTime() - Number(summary.elapsed_seconds || 0) * 1000);
  }
  if (!started || Number.isNaN(started.getTime())) return null;
  return new Date(started.getTime() + Number(stage.start_seconds || 0) * 1000).toISOString();
}

function workflowDetailContent(name, stage, summary) {
  const values = stage.metrics || {};
  const duration = `${fixed(stage.duration_seconds, 2)}s`;
  if (name === "entry") return {
    title: "Gate Entry & Number Plate",
    subtitle: "Vehicle arrival and multi-frame ANPR",
    kpis: [detailKpi("Gate in time (IST)", formatWorkflowClock(workflowGateTime(summary, "entry"))), detailKpi("Primary plate", values.primary_plate || "Review"), detailKpi("Plate status", values.primary_plate_status || "Review"), detailKpi("Valid OCR", values.valid_observations ?? 0), detailKpi("Clip duration", duration)],
    copy: "The entry analyzer detects plates across multiple frames and selects the strongest valid vehicle identity. Gate In is a demo-clock time derived from the analysis start and entry-video offset; it is not the original CCTV capture time.",
  };
  if (name === "unloading") return {
    title: "Paddy Unloading",
    subtitle: "Activity, time, workforce and estimated bags",
    kpis: [detailKpi("Active time", `${fixed(values.active_duration_seconds, 1)}s`), detailKpi("Estimated bags", values.estimated_bags ?? 0), detailKpi("Peak workers", values.peak_workers ?? 0), detailKpi("Average workers", fixed(values.average_workers, 1))],
    copy: `Vision observed unloading activity for ${fixed((values.activity_ratio || 0) * 100, 1)}% of the segment. Bag count remains an estimate until an operator confirms the tally.`,
  };
  if (name === "counter") return {
    title: "Paddy Bag Counter",
    subtitle: "Inbound conveyor line-crossing evidence",
    kpis: [detailKpi("Paddy bags", values.count ?? 0), detailKpi("Confidence", values.confidence || "Review"), detailKpi("Evidence frames", values.evidence_count ?? 0), detailKpi("Clip duration", duration)],
    copy: "Each separated paddy-bag crossing is recorded with its timestamp. Camera-specific calibration and operator verification protect the inward count.",
  };
  if (name === "loading") return {
    title: "Loading Bay Packages",
    subtitle: "De-duplicated cartons moving toward the vehicle",
    kpis: [detailKpi("Packages", values.count ?? 0), detailKpi("Confidence", values.confidence || "Review"), detailKpi("Direction", values.direction || "Toward vehicle"), detailKpi("Evidence frames", values.evidence_count ?? 0)],
    copy: "The counter now requires sustained conveyor clearance before rearming, reducing duplicate events. Every package event has an evidence image, confidence score and review status.",
  };
  return {
    title: "Exit Gate Rear-Lane ANPR",
    subtitle: "Rear vehicle plate with opposite-lane rejection",
    kpis: [detailKpi("Gate out time (IST)", formatWorkflowClock(workflowGateTime(summary, "exit"))), detailKpi("Exit plate", values.primary_plate || "Review"), detailKpi("Plate status", values.primary_plate_status || "Review"), detailKpi("Target view", values.target_view || "Rear"), detailKpi("ROI/geometry ignored", values.ignored_by_roi_and_geometry ?? values.ignored_outside_roi_detections ?? 0)],
    copy: "Exit ANPR uses a calibrated lower rear-lane region and merges nearby similar OCR tracks. Gate Out is a demo-clock time derived from the analysis start and exit-video offset; production requires a real camera timestamp.",
  };
}

function workflowEventsTable(name, stage) {
  const events = stage.metrics?.events || [];
  if (!events.length || !["counter", "loading"].includes(name)) return "";
  return `<details class="workflow-events" ${name === "loading" ? "open" : ""}><summary>View ${events.length} crossing events</summary><div class="table-wrap"><table><thead><tr><th>#</th><th>Video time</th><th>Confidence</th><th>Direction</th><th>Evidence</th></tr></thead><tbody>` +
    events.map((event, index) => `<tr><td>${event.bag_number}</td><td>${fixed(event.timestamp_seconds, 2)}s</td><td>${event.confidence_score == null ? "Review" : fixed(event.confidence_score, 3)}</td><td>${esc(event.direction || "Calibrated line")}</td><td><a class="evidence-link" target="_blank" href="/api/full-workflow/stage/${name}/evidence?event=${index + 1}">Open image</a></td></tr>`).join("") +
    `</tbody></table></div></details>`;
}

function viewWorkflowStage(name) {
  const output = $("workflowOutputVideo");
  $("workflowOutputTitle").textContent = `${name.charAt(0).toUpperCase()}${name.slice(1)} analysis output`;
  $("workflowOutputPlaceholder").classList.add("hidden");
  output.src = `/media/full-workflow/stage/${name}?t=${Date.now()}`;
  output.classList.remove("hidden");
  output.load();
  output.scrollIntoView({behavior: "smooth", block: "center"});
}

let lastWorkflowSummary = null;
let lastWorkflowLive = false;

const verifyLabels = {entry: "plate number", exit: "plate number", unloading: "bag count", counter: "bag count", loading: "package count"};

async function verifyWorkflowStage(name, action) {
  let value = null;
  if (action === "EDIT") {
    const stage = lastWorkflowSummary?.stages?.[name] || {};
    const metrics = stage.metrics || {};
    const detected = stage.verification?.value ?? (["entry", "exit"].includes(name) ? metrics.primary_plate : name === "unloading" ? metrics.estimated_bags : metrics.count);
    const entered = window.prompt(`Enter the corrected ${verifyLabels[name]}`, detected ?? "");
    if (entered === null) return;
    value = entered.trim();
  }
  const response = await fetch(`/api/full-workflow/stage/${name}/verify`, {
    method: "PATCH",
    headers: {"Content-Type": "application/json"},
    body: JSON.stringify({action, value}),
  });
  if (!response.ok) {
    window.alert(await responseDetail(response, "Could not save the verification"));
    return;
  }
  // Redraw the stage cards; this also refreshes the Overview verification health.
  const state = await (await fetch("/api/full-workflow/status")).json();
  let summary = state.summary || state.partial;
  let live = !state.summary && state.status === "running";
  if (!summary) {
    const latest = await fetch("/api/full-workflow/latest");
    summary = latest.ok ? await latest.json() : null;
    live = false;
  }
  if (summary) renderFullWorkflowResults(summary, live);
}

function renderFullWorkflowResults(summary, live = false) {
  lastWorkflowSummary = summary;
  lastWorkflowLive = live;
  const completed = Object.values(summary.stages).filter((item) => item.status === "COMPLETED").length;
  const entryMetrics = summary.stages.entry?.metrics || {};
  const exitMetrics = summary.stages.exit?.metrics || {};
  const pending = (name) => !["COMPLETED", "FAILED"].includes(summary.stages[name]?.status);
  $("fullWorkflowMetrics").innerHTML = [
    metric("Run", live ? "In progress" : `#${summary.demo_run_id}`),
    metric("Stages completed", `${completed}/5`),
    metric("Gate in time", pending("entry") ? "Waiting…" : formatWorkflowClock(workflowGateTime(summary, "entry"))),
    metric("Entry plate", pending("entry") ? "Waiting…" : esc(entryMetrics.primary_plate || "REVIEW")),
    metric("Paddy count", pending("counter") ? "Waiting…" : summary.stages.counter.metrics?.count ?? 0),
    metric("Loaded packages", pending("loading") ? "Waiting…" : summary.stages.loading.metrics?.count ?? 0),
    metric("Exit plate", pending("exit") ? "Waiting…" : esc(exitMetrics.primary_plate || "REVIEW")),
    metric("Gate out time", pending("exit") ? "Waiting…" : formatWorkflowClock(workflowGateTime(summary, "exit"))),
    metric("Total processing", live ? "Running…" : `${fixed(summary.elapsed_seconds, 1)}s`),
  ].join("");
  $("fullWorkflowStageCards").innerHTML = workflowStages.map((name, index) => {
    const stage = summary.stages[name];
    if (!stage) return "";
    const stageDone = stage.status === "COMPLETED";
    const canView = stageDone && Boolean(stage.output_video || stage.segment_video);
    const detail = workflowDetailContent(name, stage, summary);
    const reviewClass = name === "exit" ? "rear-filter-note" : "";
    const tagClass = stageDone ? "ok" : (["PENDING", "RUNNING"].includes(stage.status) ? "review" : "rejected");
    const evidenceLink = stageDone ? `<a target="_blank" href="/api/full-workflow/stage/${name}/evidence">Open key evidence</a>` : "";
    const stageNote = stage.status === "PENDING" ? "Waiting for the earlier stages to finish." : stage.status === "RUNNING" ? "Analyzing this stage now… results appear here as soon as it finishes." : "";
    const check = stage.verification;
    const verifyControls = !stageDone ? "" :
      `<span class="verify-state ${check ? "is-verified" : ""}">${check ? `✔ ${check.edited ? "Edited" : "Verified"}: ${esc(check.value)}` : "Needs review"}</span>` +
      `<button class="verify-button" onclick="verifyWorkflowStage('${name}','VERIFY')">${check ? "Re-verify" : "Verify"}</button>` +
      `<button class="verify-button secondary" onclick="verifyWorkflowStage('${name}','EDIT')">Edit</button>` +
      (check ? `<button class="verify-button secondary" onclick="verifyWorkflowStage('${name}','UNDO')">Undo</button>` : "");
    return `<article class="panel workflow-detail-section" id="workflow-detail-${name}"><div class="workflow-detail-header"><span class="workflow-detail-number">${index + 1}</span><div class="workflow-detail-title"><h3>${detail.title}</h3><p>${detail.subtitle} · ${fixed(stage.start_seconds, 2)}–${fixed(stage.end_seconds, 2)}s</p></div><span class="tag ${tagClass}">${esc(stage.status.replaceAll("_", " "))}</span></div>` +
      `<div class="workflow-detail-kpis">${detail.kpis.join("")}</div><div class="workflow-detail-body"><div class="workflow-detail-copy">${stageNote ? `<p class="stage-live-note">${stageNote}</p>` : detail.copy}<div class="demo-review-note ${reviewClass}">${name === "exit" ? "Rear view is enforced by camera geometry and lane ROI; it is not a trained front/rear classifier." : "Demo result · operator verification remains part of the production workflow."}</div></div><div class="workflow-detail-actions"><button ${canView ? "" : "disabled"} onclick="viewWorkflowStage('${name}')">Play annotated stage</button>${evidenceLink}</div><div class="workflow-verify-row">${verifyControls}</div></div>` + workflowEventsTable(name, stage) + `</article>`;
  }).join("");
  updateWorkflowTimeline(null, summary.stages, summary);
  $("fullWorkflowResults").classList.remove("hidden");
  if (!live) loadFullWorkflowRuns();
  loadOverview();
}

async function loadFullWorkflowRuns() {
  const response = await fetch("/api/full-workflow/runs");
  const runs = await response.json();
  $("fullWorkflowRunRows").innerHTML = runs.map((run) => {
    const time = new Date(run.completed_at_utc).toLocaleString("en-IN", {timeZone: "Asia/Kolkata"});
    const complete = Object.values(run.result.stages || {}).filter((stage) => stage.status === "COMPLETED").length;
    return `<tr><td>#${run.id}</td><td>${esc(time)} IST</td><td><span class="tag ${run.status === "COMPLETED" ? "ok" : "review"}">${esc(run.status.replaceAll("_", " "))}</span></td>` +
      `<td>${esc(run.source_video)}</td><td>${complete}/5 completed</td></tr>`;
  }).join("") || `<tr><td colspan="5">No combined demo runs saved yet.</td></tr>`;
}

function updateOverviewRun(state) {
  const panel = $("overviewRunProgress");
  const active = state.status !== "idle";
  panel.classList.toggle("hidden", !active);
  setOverviewUploadBusy(state.status === "running");
  if (!active) return;
  const percent = Math.round(state.progress * 100);
  $("overviewRunBar").style.width = `${percent}%`;
  $("overviewRunPercent").textContent = `${percent}%`;
  $("overviewRunMessage").textContent = state.status === "failed" ? `Failed: ${state.error || "analysis error"}` : state.message;
  const stages = (state.summary || state.partial || {}).stages || {};
  workflowStages.forEach((name) => {
    const status = stages[name]?.status || "PENDING";
    $(`overviewChip-${name}`).dataset.status = status === "PENDING" ? "WAITING" : status;
  });
}

function setOverviewUploadBusy(busy) {
  $("overviewUploadFile").disabled = busy;
  $("overviewDropzone").classList.toggle("is-disabled", busy);
  $("overviewResetButton").disabled = busy;
}

function formatFileSize(bytes) {
  return bytes >= 1048576 ? `${(bytes / 1048576).toFixed(1)} MB` : `${Math.max(1, Math.round(bytes / 1024))} KB`;
}

async function handleOverviewUpload(file) {
  const info = $("overviewUploadInfo");
  info.className = "";
  if (!file.name.toLowerCase().endsWith(".mp4")) {
    info.className = "error";
    info.textContent = "Only MP4 videos are supported.";
    return;
  }
  setOverviewUploadBusy(true);
  $("overviewRunProgress").classList.remove("hidden");
  workflowStages.forEach((name) => { $(`overviewChip-${name}`).dataset.status = "WAITING"; });
  const showUpload = (fraction) => {
    const percent = Math.round(fraction * 100);
    $("overviewRunBar").style.width = `${percent}%`;
    $("overviewRunPercent").textContent = `${percent}%`;
    $("overviewRunMessage").textContent = `Uploading ${file.name} (${formatFileSize(file.size)})`;
  };
  showUpload(0);
  info.textContent = `Uploading ${file.name}…`;
  try {
    const uploaded = await uploadWorkflowVideo(file, showUpload);
    $("fullVideoPath").value = uploaded.video_path;
    if (!stitchedRangesFit(uploaded.duration_seconds)) {
      $("overviewRunProgress").classList.add("hidden");
      info.className = "error";
      info.textContent = STITCHED_TOO_SHORT(uploaded.duration_seconds);
      return;
    }
    document.querySelector('input[name="fullMode"][value="stitched"]').checked = true;
    setFullWorkflowMode();
    info.className = "success";
    info.textContent = `${uploaded.filename} · ${fixed(uploaded.duration_seconds, 1)}s · analysis started`;
    await startFullWorkflowAnalysis();
  } catch (error) {
    $("overviewRunProgress").classList.add("hidden");
    info.className = "error";
    info.textContent = error.message;
  } finally {
    setOverviewUploadBusy(fullWorkflowPolling !== null);
  }
}

async function changeOverviewView(action, question) {
  if (question && !window.confirm(question)) return;
  const response = await fetch(`/api/overview/${action}`, {method: "POST"});
  if (!response.ok) {
    window.alert(await responseDetail(response, "Could not change the dashboard view"));
    return;
  }
  window.location.reload();
}

async function pollFullWorkflowStatus() {
  const state = await (await fetch("/api/full-workflow/status")).json();
  updateOverviewRun(state);
  $("fullWorkflowProgress").classList.toggle("hidden", state.status === "idle");
  $("fullWorkflowProgressBar").style.width = `${Math.round(state.progress * 100)}%`;
  $("fullWorkflowProgressPercent").textContent = `${Math.round(state.progress * 100)}%`;
  $("fullWorkflowProgressMessage").textContent = state.message;
  $("fullWorkflowError").textContent = state.error || "";
  if (state.status === "running" && state.partial) {
    // Live update: redraw the stage cards, KPIs and Overview only when a stage changes.
    const signature = Object.values(state.partial.stages || {}).map((stage) => `${stage.name}:${stage.status}`).join("|");
    if (signature !== lastWorkflowSignature) {
      lastWorkflowSignature = signature;
      renderFullWorkflowResults(state.partial, true);
    }
  } else if (state.status === "running") {
    updateWorkflowTimeline(state.stage);
  }
  if (state.status === "completed" && state.summary) {
    clearInterval(fullWorkflowPolling);
    fullWorkflowPolling = null;
    lastWorkflowSignature = "";
    $("fullWorkflowRunButton").disabled = false;
    renderFullWorkflowResults(state.summary);
  }
  if (state.status === "failed") {
    clearInterval(fullWorkflowPolling);
    fullWorkflowPolling = null;
    $("fullWorkflowRunButton").disabled = false;
  }
}

async function loadInwardReceipts() {
  const receipts = await (await fetch("/api/inward-receipts")).json();
  $("inwardRows").innerHTML = receipts.map((receipt) => {
    const statusClass = receipt.status === "READY" ? "ok" : "action";
    const bags = receipt.bag_count === null ? "Pending" :
      `${receipt.bag_count}${receipt.count_verified ? " verified" : " estimated"}`;
    const weight = receipt.total_weight_kg === null ? "Pending" : `${fixed(receipt.total_weight_kg, 1)} kg`;
    const recordedTime = new Date(receipt.recorded_at_utc).toLocaleString("en-IN", {timeZone: "Asia/Kolkata"});
    return `<tr><td><strong>${esc(receipt.receipt_number)}</strong></td><td>${esc(recordedTime)} IST</td><td>${esc(receipt.plate)}</td>` +
      `<td>${receipt.gate_event_id ? `#${receipt.gate_event_id}` : "—"}</td><td>#${receipt.session_id}</td>` +
      `<td>${bags}</td><td>${weight}</td><td>${fixed(receipt.unloading_seconds, 1)}s</td>` +
      `<td><span class="tag ${statusClass}">${esc(receipt.status.replaceAll("_", " "))}</span></td></tr>`;
  }).join("") || `<tr><td colspan="9">No inward records yet.</td></tr>`;
}

let ownerChatBusy = false;
const ownerChatWelcome = "Vanakkam! Ask naturally about the latest demo, vehicle plates, bag counts, unloading, loading, workers, weight or pending reviews.";

function renderOwnerChatSuggestions(suggestions) {
  const container = $("ownerChatQuick");
  container.replaceChildren();
  (suggestions || []).slice(0, 4).forEach((question) => {
    const button = document.createElement("button");
    button.type = "button";
    button.textContent = question;
    button.addEventListener("click", () => askOwnerAssistant(question));
    container.appendChild(button);
  });
}

function resetOwnerChat() {
  if (ownerChatBusy) return;
  $("ownerChatMessages").innerHTML = `<div class="owner-chat-message assistant"><b>Mill Assistant</b><p>${esc(ownerChatWelcome)}</p></div>`;
  $("ownerChatInput").value = "";
  renderOwnerChatSuggestions([
    "Give me the complete status",
    "How many bags were counted?",
    "What are the entry and exit plates?",
    "What items are pending review?",
  ]);
  $("ownerChatInput").focus();
}

function setOwnerChatOpen(open) {
  const panel = $("ownerChatPanel");
  const launcher = $("ownerChatLauncher");
  panel.classList.toggle("hidden", !open);
  launcher.classList.toggle("open", open);
  launcher.setAttribute("aria-expanded", String(open));
  launcher.setAttribute("aria-label", open ? "Minimize Mill Owner Assistant" : "Open Mill Owner Assistant");
  if (open) window.setTimeout(() => $("ownerChatInput").focus(), 80);
}

async function askOwnerAssistant(question) {
  if (!question || ownerChatBusy) return;
  setOwnerChatOpen(true);
  const messages = $("ownerChatMessages");
  const input = $("ownerChatInput");
  const send = $("ownerChatSend");
  messages.insertAdjacentHTML("beforeend", `<div class="owner-chat-message user"><b>You</b><p>${esc(question)}</p></div>`);
  messages.insertAdjacentHTML("beforeend", `<div id="ownerChatThinking" class="owner-chat-message assistant thinking"><b>Mill Assistant</b><p><i></i><i></i><i></i></p></div>`);
  messages.scrollTop = messages.scrollHeight;
  ownerChatBusy = true;
  input.disabled = true;
  send.disabled = true;
  try {
    const response = await fetch("/api/owner-chat", {
      method: "POST",
      headers: {"Content-Type": "application/json"},
      body: JSON.stringify({message: question}),
    });
    const body = await response.json();
    const answer = response.ok ? body.answer : (body.detail || "I could not read the workflow data.");
    $("ownerChatThinking")?.remove();
    messages.insertAdjacentHTML("beforeend", `<div class="owner-chat-message assistant"><b>Mill Assistant</b><p>${esc(answer)}</p></div>`);
    if (response.ok) renderOwnerChatSuggestions(body.suggestions);
  } catch {
    $("ownerChatThinking")?.remove();
    messages.insertAdjacentHTML("beforeend", `<div class="owner-chat-message assistant"><b>Mill Assistant</b><p>The local assistant is unavailable. Please confirm that the project server is running.</p></div>`);
  } finally {
    ownerChatBusy = false;
    input.disabled = false;
    send.disabled = false;
    input.focus();
    messages.scrollTop = messages.scrollHeight;
  }
}

$("uploadButton").addEventListener("click", uploadSelectedVideo);
$("runButton").addEventListener("click", async () => {
  $("runButton").disabled = true;
  $("resultsSection").classList.add("hidden");
  $("progressPanel").classList.remove("hidden");
  const payload = {
    video_path: $("videoPath").value,
    frame_stride: Number($("frameStride").value),
    detector_confidence: Number($("detectorConfidence").value),
    minimum_votes: Number($("minimumVotes").value),
  };
  const response = await fetch("/api/analyze", {
    method: "POST",
    headers: {"Content-Type": "application/json"},
    body: JSON.stringify(payload),
  });
  if (!response.ok) {
    $("errorMessage").textContent = await responseDetail(response, "Could not start analysis");
    $("runButton").disabled = false;
    return;
  }
  $("inputVideo").src = `/media/input?t=${Date.now()}`;
  polling = setInterval(pollStatus, 1000);
  pollStatus();
});

$("unloadingRunButton").addEventListener("click", async () => {
  $("unloadingRunButton").disabled = true;
  $("runButton").disabled = true;
  $("unloadingResults").classList.add("hidden");
  $("unloadingProgress").classList.remove("hidden");
  const gateValue = $("unloadingGateEvent").value;
  if (!gateValue) {
    $("unloadingError").textContent = "Select a Gate Entry before starting unloading analysis.";
    $("unloadingRunButton").disabled = false;
    $("runButton").disabled = false;
    return;
  }
  const payload = {
    video_path: $("unloadingVideoPath").value,
    gate_event_id: gateValue ? Number(gateValue) : null,
    unloading_mode: $("unloadingMode").value,
  };
  const response = await fetch("/api/unloading/analyze", {
    method: "POST",
    headers: {"Content-Type": "application/json"},
    body: JSON.stringify(payload),
  });
  if (!response.ok) {
    $("unloadingError").textContent = await responseDetail(response, "Could not start unloading analysis");
    $("unloadingRunButton").disabled = false;
    $("runButton").disabled = false;
    return;
  }
  $("unloadingInputVideo").src = `/media/unloading/input?t=${Date.now()}`;
  unloadingPolling = setInterval(pollUnloadingStatus, 1000);
  pollUnloadingStatus();
});

$("loadingRunButton").addEventListener("click", async () => {
  $("loadingRunButton").disabled = true;
  $("loadingResults").classList.add("hidden");
  $("loadingProgress").classList.remove("hidden");
  $("loadingError").textContent = "";
  const plate = $("loadingVehiclePlate").value.trim().toUpperCase();
  const dispatchOrder = $("loadingDispatchOrder").value.trim();
  const product = $("loadingProduct").value.trim();
  if (!plate || !dispatchOrder || !product) {
    $("loadingError").textContent = "Vehicle plate, dispatch order and product are required.";
    $("loadingRunButton").disabled = false;
    return;
  }
  const expectedText = $("loadingExpectedCount").value.trim();
  const weightText = $("loadingPackageWeight").value.trim();
  const response = await fetch("/api/loading-bay/analyze", {
    method: "POST",
    headers: {"Content-Type": "application/json"},
    body: JSON.stringify({
      video_path: $("loadingVideoPath").value.trim(),
      vehicle_plate: plate,
      dispatch_order: dispatchOrder,
      product_name: product,
      customer_name: $("loadingCustomer").value.trim() || null,
      expected_package_count: expectedText === "" ? null : Number(expectedText),
      package_weight_kg: weightText === "" ? null : Number(weightText),
    }),
  });
  if (!response.ok) {
    $("loadingError").textContent = await responseDetail(response, "Could not start Loading Bay analysis");
    $("loadingRunButton").disabled = false;
    return;
  }
  $("loadingInputVideo").src = `/media/loading-bay/input?t=${Date.now()}`;
  $("loadingInputVideo").load();
  loadingBayPolling = setInterval(pollLoadingStatus, 500);
  pollLoadingStatus();
});

$("exitRunButton").addEventListener("click", async () => {
  $("exitRunButton").disabled = true;
  $("exitResults").classList.add("hidden");
  $("exitProgress").classList.remove("hidden");
  $("exitError").textContent = "";
  const response = await fetch("/api/exit-gate/analyze", {
    method: "POST",
    headers: {"Content-Type": "application/json"},
    body: JSON.stringify({
      video_path: $("exitVideoPath").value.trim(),
      frame_stride: Number($("exitFrameStride").value),
      detector_confidence: Number($("exitDetectorConfidence").value),
      minimum_votes: Number($("exitMinimumVotes").value),
    }),
  });
  if (!response.ok) {
    $("exitError").textContent = await responseDetail(response, "Could not start Exit Gate analysis");
    $("exitRunButton").disabled = false;
    return;
  }
  $("exitInputVideo").src = `/media/exit-gate/input?t=${Date.now()}`;
  $("exitInputVideo").load();
  exitGatePolling = setInterval(pollExitStatus, 1000);
  pollExitStatus();
});

const WORKFLOW_STAGE_LABELS = {entry: "Entry", unloading: "Unloading", counter: "Bag Counter", loading: "Rice Loading", exit: "Exit"};
const fullWorkflowMode = () => document.querySelector('input[name="fullMode"]:checked')?.value || "stitched";

function setFullWorkflowMode() {
  const perStage = fullWorkflowMode() === "stages";
  $("fullUploadStitched").classList.toggle("hidden", perStage);
  $("fullUploadStages").classList.toggle("hidden", !perStage);
}

const STITCHED_TOO_SHORT = (seconds) =>
  `This video is only ${fixed(seconds, 1)}s, shorter than the standard 63 s demo layout. Use “Separate clip for each stage” on the Full Demo page for other videos.`;

function uploadWorkflowVideo(file, onProgress = null) {
  // XMLHttpRequest (not fetch) so the browser can report real upload progress.
  return new Promise((resolve, reject) => {
    const request = new XMLHttpRequest();
    request.open("POST", "/api/full-workflow/upload");
    request.setRequestHeader("Content-Type", file.type || "video/mp4");
    request.setRequestHeader("X-File-Name", encodeURIComponent(file.name));
    if (onProgress) {
      request.upload.onprogress = (event) => {
        if (event.lengthComputable) onProgress(event.loaded / event.total);
      };
    }
    request.onload = () => {
      let body = null;
      try { body = JSON.parse(request.responseText); } catch { /* non-JSON error body */ }
      if (request.status >= 200 && request.status < 300 && body) resolve(body);
      else reject(new Error(typeof body?.detail === "string" ? body.detail : "Upload failed"));
    };
    request.onerror = () => reject(new Error("Upload failed. Check the connection and try again."));
    request.send(file);
  });
}

function stitchedRangesFit(duration) {
  return ["entryEnd", "unloadingEnd", "counterEnd", "loadingEnd", "exitEnd"]
    .every((id) => Number($(id).value) <= duration + 0.25);
}

async function handleStitchedUpload(file) {
  const info = $("fullUploadInfo");
  info.className = "";
  info.textContent = `Uploading ${file.name}…`;
  $("fullWorkflowRunButton").disabled = true;
  try {
    const uploaded = await uploadWorkflowVideo(file);
    workflowUploads.stitched = uploaded;
    $("fullVideoPath").value = uploaded.video_path;
    info.className = "success";
    info.textContent = `${uploaded.filename} uploaded · ${fixed(uploaded.duration_seconds, 1)}s`;
    if ($("fullAutoStart").checked) {
      if (stitchedRangesFit(uploaded.duration_seconds)) {
        await startFullWorkflowAnalysis();
        return;
      }
      info.className = "error";
      info.textContent = `${uploaded.filename} uploaded. ${STITCHED_TOO_SHORT(uploaded.duration_seconds)}`;
    }
  } catch (error) {
    info.className = "error";
    info.textContent = error.message;
  }
  $("fullWorkflowRunButton").disabled = false;
}

async function handleStageUpload(stage, file) {
  const status = $(`stageStatus-${stage}`);
  status.className = "";
  status.textContent = `Uploading ${file.name}…`;
  try {
    const uploaded = await uploadWorkflowVideo(file);
    workflowUploads.stages[stage] = uploaded;
    status.className = "success";
    status.textContent = `${uploaded.filename} · ${fixed(uploaded.duration_seconds, 1)}s`;
  } catch (error) {
    delete workflowUploads.stages[stage];
    status.className = "error";
    status.textContent = error.message;
    return;
  }
  const missing = workflowStages.filter((name) => !workflowUploads.stages[name]);
  $("fullStageUploadHint").textContent = missing.length
    ? `Still needed: ${missing.map((name) => WORKFLOW_STAGE_LABELS[name]).join(", ")}`
    : "All five clips uploaded.";
  if (!missing.length && $("fullAutoStart").checked) await startFullWorkflowAnalysis();
}

async function startFullWorkflowAnalysis() {
  const perStage = fullWorkflowMode() === "stages";
  if (perStage && workflowStages.some((name) => !workflowUploads.stages[name])) {
    $("fullWorkflowProgress").classList.remove("hidden");
    $("fullWorkflowError").textContent = "Upload a clip for every stage first.";
    return;
  }
  $("fullWorkflowRunButton").disabled = true;
  $("fullWorkflowResults").classList.add("hidden");
  $("fullWorkflowProgress").classList.remove("hidden");
  $("fullWorkflowError").textContent = "";
  lastWorkflowSignature = "";
  updateWorkflowTimeline();
  const payload = {
    video_path: $("fullVideoPath").value.trim(),
    entry_start: Number($("entryStart").value),
    entry_end: Number($("entryEnd").value),
    unloading_start: Number($("unloadingStart").value),
    unloading_end: Number($("unloadingEnd").value),
    counter_start: Number($("counterStart").value),
    counter_end: Number($("counterEnd").value),
    loading_start: Number($("loadingStart").value),
    loading_end: Number($("loadingEnd").value),
    exit_start: Number($("exitStart").value),
    exit_end: Number($("exitEnd").value),
    frame_stride: Number($("fullFrameStride").value),
    detector_confidence: Number($("fullDetectorConfidence").value),
    minimum_votes: Number($("fullMinimumVotes").value),
  };
  if (perStage) {
    payload.stage_videos = Object.fromEntries(workflowStages.map((name) => [name, workflowUploads.stages[name].video_path]));
  }
  const response = await fetch("/api/full-workflow/analyze", {
    method: "POST",
    headers: {"Content-Type": "application/json"},
    body: JSON.stringify(payload),
  });
  if (!response.ok) {
    $("fullWorkflowError").textContent = await responseDetail(response, "Could not start the combined workflow");
    $("fullWorkflowRunButton").disabled = false;
    return;
  }
  $("fullWorkflowInputVideo").src = `/media/full-workflow/input?t=${Date.now()}`;
  $("fullWorkflowInputVideo").load();
  fullWorkflowPolling = setInterval(pollFullWorkflowStatus, 1000);
  pollFullWorkflowStatus();
}

$("fullWorkflowRunButton").addEventListener("click", startFullWorkflowAnalysis);
document.querySelectorAll('input[name="fullMode"]').forEach((radio) => radio.addEventListener("change", setFullWorkflowMode));
$("overviewUploadFile").addEventListener("change", (event) => {
  const file = event.target.files[0];
  event.target.value = "";
  if (file) handleOverviewUpload(file);
});
{
  const zone = $("overviewDropzone");
  ["dragenter", "dragover"].forEach((name) => zone.addEventListener(name, (event) => {
    event.preventDefault();
    if (!$("overviewUploadFile").disabled) zone.classList.add("is-dragging");
  }));
  ["dragleave", "drop"].forEach((name) => zone.addEventListener(name, (event) => {
    event.preventDefault();
    zone.classList.remove("is-dragging");
  }));
  zone.addEventListener("drop", (event) => {
    const file = event.dataTransfer?.files?.[0];
    if (file && !$("overviewUploadFile").disabled) handleOverviewUpload(file);
  });
}
$("overviewResetButton").addEventListener("click", () => changeOverviewView(
  "reset",
  "Reset the dashboard to zero for a fresh demo?\n\nNothing is deleted: saved records are only hidden and can be brought back with “Show saved records”.",
));
$("fullUploadFile").addEventListener("change", (event) => {
  const file = event.target.files[0];
  if (file) handleStitchedUpload(file);
});
workflowStages.forEach((stage) => {
  $(`stageFile-${stage}`).addEventListener("change", (event) => {
    const file = event.target.files[0];
    if (file) handleStageUpload(stage, file);
  });
});

$("themeToggle").addEventListener("click", () => {
  applyTheme(document.body.dataset.theme === "light" ? "dark" : "light");
});

document.querySelectorAll(".nav-item").forEach((button) =>
  button.addEventListener("click", () => showPage(button.dataset.page))
);
document.querySelectorAll("[data-go]").forEach((button) =>
  button.addEventListener("click", () => showPage(button.dataset.go))
);
document.querySelectorAll("[data-question]").forEach((button) =>
  button.addEventListener("click", () => askOwnerAssistant(button.dataset.question))
);
$("chatForm").addEventListener("submit", (event) => {
  event.preventDefault();
  const question = $("chatInput").value.trim();
  if (!question) return;
  $("chatInput").value = "";
  askOwnerAssistant(question);
});
$("ownerChatLauncher").addEventListener("click", () =>
  setOwnerChatOpen($("ownerChatPanel").classList.contains("hidden"))
);
$("ownerChatClose").addEventListener("click", () => setOwnerChatOpen(false));
$("ownerChatReset").addEventListener("click", resetOwnerChat);
document.querySelectorAll("[data-chat-question]").forEach((button) =>
  button.addEventListener("click", () => askOwnerAssistant(button.dataset.chatQuestion))
);
$("ownerChatForm").addEventListener("submit", (event) => {
  event.preventDefault();
  const question = $("ownerChatInput").value.trim();
  if (!question) return;
  $("ownerChatInput").value = "";
  askOwnerAssistant(question);
});
document.addEventListener("keydown", (event) => {
  if (event.key === "Escape" && !$("ownerChatPanel").classList.contains("hidden")) {
    setOwnerChatOpen(false);
    $("ownerChatLauncher").focus();
  }
});

loadGateEvents();
loadUnloadingSessions();
updateSystemClock();
setInterval(updateSystemClock, 1000);
loadOverview();
loadInwardReceipts();
loadLoadingSessions();
loadExitEvents();
loadFullWorkflowRuns();
applyTheme(localStorage.getItem("riceMillTheme") || "dark");
getStatus().then((state) => {
  setStatus(state.status);
  if (state.status === "completed" && state.summary) renderResults(state.summary);
  if (state.status === "running") {
    polling = setInterval(pollStatus, 1000);
    pollStatus();
  }
});
fetch("/api/unloading/status").then((response) => response.json()).then((state) => {
  if (state.status === "completed" && state.summary) renderUnloadingResults(state.summary);
  if (state.status === "running") {
    unloadingPolling = setInterval(pollUnloadingStatus, 1000);
    pollUnloadingStatus();
  }
});
fetch("/api/loading-bay/status").then((response) => response.json()).then((state) => {
  if (state.status === "completed" && state.summary) renderLoadingResults(state.summary);
  if (state.status === "running") {
    loadingBayPolling = setInterval(pollLoadingStatus, 500);
    pollLoadingStatus();
  }
});
fetch("/api/exit-gate/status").then((response) => response.json()).then((state) => {
  if (state.status === "completed" && state.summary) renderExitResults(state.summary);
  if (state.status === "running") {
    exitGatePolling = setInterval(pollExitStatus, 1000);
    pollExitStatus();
  }
});
fetch("/api/full-workflow/status").then((response) => response.json()).then((state) => {
  if (state.status === "completed" && state.summary) renderFullWorkflowResults(state.summary);
  if (state.status === "running") {
    fullWorkflowPolling = setInterval(pollFullWorkflowStatus, 1000);
    pollFullWorkflowStatus();
  }
  if (state.status === "idle") {
    fetch("/api/full-workflow/latest").then((response) => response.ok ? response.json() : null).then((summary) => {
      if (summary) renderFullWorkflowResults(summary);
    });
  }
});
