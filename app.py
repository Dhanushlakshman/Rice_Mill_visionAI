"""Local FastAPI server and browser dashboard for the Gate ANPR POC."""

from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
from copy import deepcopy
from dataclasses import fields
from datetime import datetime, timedelta, timezone
import hashlib
import json
from pathlib import Path
import re
from threading import Lock, Thread
from typing import Any
from urllib.parse import unquote
from uuid import uuid4

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
import cv2
import yaml

from analytics.unloading_analyzer import (
    UnloadingAnalysisConfig,
    analyze_unloading_video,
)
from analytics.conveyor_bag_counter import BagCounterConfig, count_conveyor_bags
from analytics.full_workflow import (
    STAGE_ORDER,
    WorkflowStageRange,
    run_full_workflow,
)
from analytics.video_analyzer import VideoAnalysisConfig, analyze_video
from recognition.plate_validator import validate_indian_plate
from storage.gate_event_store import GateEventStore


PROJECT_ROOT = Path(__file__).resolve().parent
FRONTEND_DIR = PROJECT_ROOT / "frontend"
DEFAULT_VIDEO = PROJECT_ROOT / "videos" / "entry_video" / "short_video_plate_detection.mp4"
DEFAULT_UNLOADING_VIDEO = PROJECT_ROOT / "videos" / "paddy_unloading" / "Rice_Unloading_mill.mp4"
DEFAULT_COUNTER_VIDEO = PROJECT_ROOT / "videos" / "counter_video" / "counter_video.mp4"
DEFAULT_LOADING_VIDEO = PROJECT_ROOT / "videos" / "loading_rice_bag" / "Loading_bags.mp4"
DEFAULT_EXIT_VIDEO = PROJECT_ROOT / "videos" / "exit_video" / "exit_video.mp4"
DEFAULT_FULL_VIDEO = PROJECT_ROOT / "videos" / "final_video" / "Full_video.mp4"
CONFIG_PATH = PROJECT_ROOT / "config" / "video_analytics.yaml"
UNLOADING_CONFIG_PATH = PROJECT_ROOT / "config" / "unloading_analytics.yaml"
BAG_COUNTER_CONFIG_PATH = PROJECT_ROOT / "config" / "bag_counter.yaml"
LOADING_COUNTER_CONFIG_PATH = PROJECT_ROOT / "config" / "loading_bay_counter.yaml"
EXIT_CONFIG_PATH = PROJECT_ROOT / "config" / "exit_gate_analytics.yaml"
OUTPUT_DIR = PROJECT_ROOT / "reports" / "video_analysis" / "dashboard_run"
UNLOADING_OUTPUT_DIR = PROJECT_ROOT / "reports" / "paddy_unloading" / "dashboard_run"
BAG_COUNTER_OUTPUT_DIR = PROJECT_ROOT / "reports" / "bag_counter" / "dashboard_run"
LOADING_OUTPUT_DIR = PROJECT_ROOT / "reports" / "loading_bay" / "dashboard_run"
EXIT_OUTPUT_DIR = PROJECT_ROOT / "reports" / "exit_gate" / "dashboard_run"
FULL_WORKFLOW_OUTPUT_DIR = PROJECT_ROOT / "reports" / "full_workflow" / "dashboard_run"
UPLOAD_DIR = PROJECT_ROOT / "videos" / "uploads"
MAX_UPLOAD_BYTES = 500 * 1024 * 1024
EVENT_STORE = GateEventStore(PROJECT_ROOT / "data" / "gate_events.db")


class AnalysisRequest(BaseModel):
    video_path: str = str(DEFAULT_VIDEO)
    frame_stride: int = Field(default=3, ge=1, le=12)
    detector_confidence: float = Field(default=0.08, ge=0.01, le=0.75)
    minimum_votes: int = Field(default=2, ge=1, le=10)


class ReviewRequest(BaseModel):
    review_status: str
    corrected_plate: str | None = None


class UnloadingRequest(BaseModel):
    video_path: str = str(DEFAULT_UNLOADING_VIDEO)
    gate_event_id: int = Field(ge=1)
    unloading_mode: str = "CONVEYOR"


class UnloadingKpiRequest(BaseModel):
    actual_bag_count: int = Field(ge=0)
    expected_bag_count: int | None = Field(default=None, ge=0)
    bag_weight_kg: float | None = Field(default=None, gt=0)
    notes: str | None = Field(default=None, max_length=500)


class BagCounterRequest(BaseModel):
    video_path: str = str(DEFAULT_COUNTER_VIDEO)
    unloading_session_id: int = Field(ge=1)


class OwnerChatRequest(BaseModel):
    message: str = Field(min_length=1, max_length=500)


class LoadingBayRequest(BaseModel):
    video_path: str = str(DEFAULT_LOADING_VIDEO)
    vehicle_plate: str = Field(min_length=4, max_length=20)
    dispatch_order: str = Field(min_length=1, max_length=80)
    product_name: str = Field(min_length=1, max_length=120)
    customer_name: str | None = Field(default=None, max_length=120)
    expected_package_count: int | None = Field(default=None, ge=0)
    package_weight_kg: float | None = Field(default=None, gt=0)


class LoadingVerifyRequest(BaseModel):
    verified_count: int = Field(ge=0)
    notes: str | None = Field(default=None, max_length=500)


class ExitAnalysisRequest(BaseModel):
    video_path: str = str(DEFAULT_EXIT_VIDEO)
    frame_stride: int = Field(default=3, ge=1, le=12)
    detector_confidence: float = Field(default=0.08, ge=0.01, le=0.75)
    minimum_votes: int = Field(default=2, ge=1, le=10)


class ExitReviewRequest(BaseModel):
    review_status: str
    corrected_plate: str | None = None
    notes: str | None = Field(default=None, max_length=500)


class FullWorkflowRequest(BaseModel):
    video_path: str = str(DEFAULT_FULL_VIDEO)
    entry_start: float = Field(default=0.0, ge=0)
    entry_end: float = Field(default=8.75, gt=0)
    unloading_start: float = Field(default=8.75, ge=0)
    unloading_end: float = Field(default=20.25, gt=0)
    counter_start: float = Field(default=20.25, ge=0)
    counter_end: float = Field(default=33.72, gt=0)
    loading_start: float = Field(default=33.72, ge=0)
    loading_end: float = Field(default=53.95, gt=0)
    exit_start: float = Field(default=53.95, ge=0)
    exit_end: float = Field(default=63.23, gt=0)
    # Optional per-stage mode: {"entry": path, ...} for all five stages. Each
    # clip must be an uploaded video; the stitched-video time ranges are ignored.
    stage_videos: dict[str, str] | None = None
    frame_stride: int = Field(default=3, ge=1, le=12)
    detector_confidence: float = Field(default=0.08, ge=0.01, le=0.75)
    minimum_votes: int = Field(default=2, ge=1, le=10)


def _load_config() -> VideoAnalysisConfig:
    with CONFIG_PATH.open("r", encoding="utf-8") as handle:
        values = yaml.safe_load(handle) or {}
    allowed = {item.name for item in fields(VideoAnalysisConfig)}
    return VideoAnalysisConfig(**{key: value for key, value in values.items() if key in allowed})


def _load_unloading_config() -> UnloadingAnalysisConfig:
    with UNLOADING_CONFIG_PATH.open("r", encoding="utf-8") as handle:
        values = yaml.safe_load(handle) or {}
    allowed = {item.name for item in fields(UnloadingAnalysisConfig)}
    return UnloadingAnalysisConfig(
        **{key: value for key, value in values.items() if key in allowed}
    )


def _load_bag_counter_config() -> BagCounterConfig:
    with BAG_COUNTER_CONFIG_PATH.open("r", encoding="utf-8") as handle:
        values = yaml.safe_load(handle) or {}
    allowed = {item.name for item in fields(BagCounterConfig)}
    return BagCounterConfig(**{key: value for key, value in values.items() if key in allowed})


def _load_loading_counter_config() -> BagCounterConfig:
    with LOADING_COUNTER_CONFIG_PATH.open("r", encoding="utf-8") as handle:
        values = yaml.safe_load(handle) or {}
    allowed = {item.name for item in fields(BagCounterConfig)}
    return BagCounterConfig(**{key: value for key, value in values.items() if key in allowed})


def _load_exit_config() -> VideoAnalysisConfig:
    base = _load_config()
    with EXIT_CONFIG_PATH.open("r", encoding="utf-8") as handle:
        overrides = yaml.safe_load(handle) or {}
    allowed = {item.name for item in fields(VideoAnalysisConfig)}
    return VideoAnalysisConfig(
        **{
            **base.__dict__,
            **{key: value for key, value in overrides.items() if key in allowed},
        }
    )


def _server_exception_handler(
    loop: asyncio.AbstractEventLoop, context: dict[str, Any]
) -> None:
    """Ignore only expected Windows disconnects from cancelled video range requests."""
    error = context.get("exception")
    expected_disconnect = isinstance(
        error, (ConnectionResetError, ConnectionAbortedError, BrokenPipeError)
    ) and getattr(error, "winerror", None) in {64, 995, 10053, 10054}
    if expected_disconnect:
        return

    previous_handler = getattr(loop, "_rice_mill_previous_exception_handler", None)
    if previous_handler is not None:
        previous_handler(loop, context)
    else:
        loop.default_exception_handler(context)


@asynccontextmanager
async def _lifespan(_: FastAPI):
    loop = asyncio.get_running_loop()
    previous_handler = loop.get_exception_handler()
    setattr(loop, "_rice_mill_previous_exception_handler", previous_handler)
    loop.set_exception_handler(_server_exception_handler)
    try:
        yield
    finally:
        loop.set_exception_handler(previous_handler)
        if hasattr(loop, "_rice_mill_previous_exception_handler"):
            delattr(loop, "_rice_mill_previous_exception_handler")


app = FastAPI(
    title="Rice Mill Vision AI - Combined Operations MVP",
    version="0.3.0",
    lifespan=_lifespan,
)
class _NoCacheStaticFiles(StaticFiles):
    """Serve dashboard assets with revalidation so edits show without a hard refresh."""

    async def get_response(self, path: str, scope: Any) -> Any:
        response = await super().get_response(path, scope)
        response.headers["Cache-Control"] = "no-cache"
        return response


app.mount("/static", _NoCacheStaticFiles(directory=FRONTEND_DIR), name="static")

_state_lock = Lock()
_state: dict[str, Any] = {
    "status": "idle",
    "progress": 0.0,
    "message": "Ready to analyze the gate video",
    "video_path": str(DEFAULT_VIDEO),
    "result": None,
    "summary": None,
    "error": None,
}
_unloading_state: dict[str, Any] = {
    "status": "idle",
    "progress": 0.0,
    "message": "Ready to analyze paddy unloading",
    "video_path": str(DEFAULT_UNLOADING_VIDEO),
    "gate_event_id": None,
    "result": None,
    "summary": None,
    "error": None,
}
_bag_counter_state: dict[str, Any] = {
    "status": "idle",
    "progress": 0.0,
    "message": "Ready to count conveyor bags",
    "video_path": str(DEFAULT_COUNTER_VIDEO),
    "unloading_session_id": None,
    "result": None,
    "summary": None,
    "error": None,
}
_loading_state: dict[str, Any] = {
    "status": "idle",
    "progress": 0.0,
    "message": "Ready to analyze a vehicle loading session",
    "video_path": str(DEFAULT_LOADING_VIDEO),
    "result": None,
    "summary": None,
    "error": None,
}
_exit_state: dict[str, Any] = {
    "status": "idle",
    "progress": 0.0,
    "message": "Ready to analyze the exit video",
    "video_path": str(DEFAULT_EXIT_VIDEO),
    "result": None,
    "summary": None,
    "error": None,
}
_full_workflow_state: dict[str, Any] = {
    "status": "idle",
    "progress": 0.0,
    "stage": None,
    "message": "Ready to analyze the combined demo video",
    "video_path": str(DEFAULT_FULL_VIDEO),
    "result": None,
    "summary": None,
    "partial": None,
    "started_at_utc": None,
    "error": None,
}


def _state_snapshot() -> dict[str, Any]:
    with _state_lock:
        return dict(_state)


def _unloading_state_snapshot() -> dict[str, Any]:
    with _state_lock:
        return dict(_unloading_state)


def _bag_counter_state_snapshot() -> dict[str, Any]:
    with _state_lock:
        return dict(_bag_counter_state)


def _loading_state_snapshot() -> dict[str, Any]:
    with _state_lock:
        return dict(_loading_state)


def _exit_state_snapshot() -> dict[str, Any]:
    with _state_lock:
        return dict(_exit_state)


def _full_workflow_state_snapshot() -> dict[str, Any]:
    with _state_lock:
        return dict(_full_workflow_state)


def _any_analysis_running() -> bool:
    return any(
        state["status"] == "running"
        for state in (
            _state, _unloading_state, _bag_counter_state, _loading_state, _exit_state,
            _full_workflow_state,
        )
    )


def _run_analysis(request: AnalysisRequest) -> None:
    def progress(value: float, message: str) -> None:
        with _state_lock:
            _state["progress"] = round(value, 4)
            _state["message"] = message

    try:
        base = _load_config()
        config = VideoAnalysisConfig(
            **{
                **base.__dict__,
                "frame_stride": request.frame_stride,
                "detector_confidence": request.detector_confidence,
                "minimum_votes": request.minimum_votes,
            }
        )
        result = analyze_video(request.video_path, OUTPUT_DIR, config, progress)
        summary = json.loads(Path(result.summary_json).read_text(encoding="utf-8"))
        summary["gate_event_ids"] = EVENT_STORE.record_analysis(summary)
        Path(result.summary_json).write_text(
            json.dumps(summary, indent=2) + "\n", encoding="utf-8"
        )
        with _state_lock:
            _state.update(
                status="completed", progress=1.0, message="Analysis complete",
                result=result.__dict__, summary=summary, error=None,
            )
    except Exception as exc:
        with _state_lock:
            _state.update(
                status="failed", message="Analysis failed",
                error=f"{type(exc).__name__}: {exc}",
            )


def _run_unloading_analysis(request: UnloadingRequest) -> None:
    def progress(value: float, message: str) -> None:
        with _state_lock:
            _unloading_state["progress"] = round(value, 4)
            _unloading_state["message"] = message

    try:
        result = analyze_unloading_video(
            request.video_path,
            UNLOADING_OUTPUT_DIR,
            _load_unloading_config(),
            request.unloading_mode,
            progress,
        )
        summary_path = Path(result.summary_json)
        summary = _with_demo_gate_times(
            json.loads(summary_path.read_text(encoding="utf-8"))
        )
        summary["gate_event_id"] = request.gate_event_id
        summary["unloading_session_id"] = EVENT_STORE.record_unloading_analysis(
            summary, request.gate_event_id
        )
        summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        with _state_lock:
            _unloading_state.update(
                status="completed", progress=1.0,
                message="Paddy unloading analysis complete",
                result=result.__dict__, summary=summary, error=None,
            )
    except Exception as exc:
        with _state_lock:
            _unloading_state.update(
                status="failed", message="Paddy unloading analysis failed",
                error=f"{type(exc).__name__}: {exc}",
            )


def _run_bag_counter(request: BagCounterRequest) -> None:
    def progress(value: float, message: str) -> None:
        with _state_lock:
            _bag_counter_state["progress"] = round(value, 4)
            _bag_counter_state["message"] = message

    try:
        result = count_conveyor_bags(
            request.video_path,
            BAG_COUNTER_OUTPUT_DIR,
            _load_bag_counter_config(),
            progress,
        )
        summary = json.loads(Path(result.summary_json).read_text(encoding="utf-8"))
        summary["unloading_session_id"] = request.unloading_session_id
        linked = EVENT_STORE.attach_bag_counter_result(
            request.unloading_session_id, summary
        )
        if linked is None:
            raise ValueError("Selected unloading session was not found")
        Path(result.summary_json).write_text(
            json.dumps(summary, indent=2) + "\n", encoding="utf-8"
        )
        with _state_lock:
            _bag_counter_state.update(
                status="completed", progress=1.0,
                message="Conveyor bag counting complete",
                result=result.__dict__, summary=summary, error=None,
            )
    except Exception as exc:
        with _state_lock:
            _bag_counter_state.update(
                status="failed", message="Conveyor bag counting failed",
                error=f"{type(exc).__name__}: {exc}",
            )


def _run_loading_bay(request: LoadingBayRequest) -> None:
    def progress(value: float, message: str) -> None:
        with _state_lock:
            _loading_state["progress"] = round(value, 4)
            _loading_state["message"] = message

    try:
        result = count_conveyor_bags(
            request.video_path,
            LOADING_OUTPUT_DIR,
            _load_loading_counter_config(),
            progress,
        )
        summary_path = Path(result.summary_json)
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        loading_session_id = EVENT_STORE.record_loading_session(
            summary,
            request.vehicle_plate,
            request.dispatch_order,
            request.product_name,
            request.customer_name,
            request.expected_package_count,
            request.package_weight_kg,
        )
        summary["loading_session_id"] = loading_session_id
        summary["vehicle_plate"] = request.vehicle_plate.strip().upper()
        summary["dispatch_order"] = request.dispatch_order.strip().upper()
        summary["product_name"] = request.product_name.strip()
        summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        with _state_lock:
            _loading_state.update(
                status="completed", progress=1.0,
                message="Loading Bay analysis complete",
                result=result.__dict__, summary=summary, error=None,
            )
    except Exception as exc:
        with _state_lock:
            _loading_state.update(
                status="failed", message="Loading Bay analysis failed",
                error=f"{type(exc).__name__}: {exc}",
            )


def _run_exit_analysis(request: ExitAnalysisRequest) -> None:
    def progress(value: float, message: str) -> None:
        with _state_lock:
            _exit_state["progress"] = round(value, 4)
            _exit_state["message"] = message

    try:
        base = _load_exit_config()
        config = VideoAnalysisConfig(
            **{
                **base.__dict__,
                "frame_stride": request.frame_stride,
                "detector_confidence": request.detector_confidence,
                "minimum_votes": request.minimum_votes,
            }
        )
        result = analyze_video(request.video_path, EXIT_OUTPUT_DIR, config, progress)
        summary_path = Path(result.summary_json)
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        summary["event_type"] = "EXIT"
        summary["exit_event_ids"] = EVENT_STORE.record_analysis(summary, "EXIT")
        summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        with _state_lock:
            _exit_state.update(
                status="completed", progress=1.0,
                message="Exit Gate analysis complete",
                result=result.__dict__, summary=summary, error=None,
            )
    except Exception as exc:
        with _state_lock:
            _exit_state.update(
                status="failed", message="Exit Gate analysis failed",
                error=f"{type(exc).__name__}: {exc}",
            )


def _full_workflow_ranges(request: FullWorkflowRequest) -> list[WorkflowStageRange]:
    return [
        WorkflowStageRange("entry", request.entry_start, request.entry_end),
        WorkflowStageRange("unloading", request.unloading_start, request.unloading_end),
        WorkflowStageRange("counter", request.counter_start, request.counter_end),
        WorkflowStageRange("loading", request.loading_start, request.loading_end),
        WorkflowStageRange("exit", request.exit_start, request.exit_end),
    ]


def _run_full_workflow(request: FullWorkflowRequest) -> None:
    def progress(value: float, stage: str, message: str) -> None:
        with _state_lock:
            _full_workflow_state["progress"] = round(value, 4)
            _full_workflow_state["stage"] = stage
            _full_workflow_state["message"] = message

    def publish_stages(stages: dict[str, Any], started_at_utc: str) -> None:
        """Expose per-stage results while the run is still going."""
        snapshot = {
            "workflow_type": "STITCHED_VIDEO_DEMO",
            "status": "RUNNING",
            "started_at_utc": started_at_utc,
            "input_video": request.video_path,
            "stages": deepcopy(stages),
        }
        with _state_lock:
            _full_workflow_state["partial"] = snapshot

    try:
        base = _load_config()
        video_config = VideoAnalysisConfig(
            **{
                **base.__dict__,
                "frame_stride": request.frame_stride,
                "detector_confidence": request.detector_confidence,
                "minimum_votes": request.minimum_votes,
            }
        )
        exit_base = _load_exit_config()
        exit_video_config = VideoAnalysisConfig(
            **{
                **exit_base.__dict__,
                "frame_stride": request.frame_stride,
                "detector_confidence": request.detector_confidence,
                "minimum_votes": request.minimum_votes,
            }
        )
        result = run_full_workflow(
            request.video_path,
            FULL_WORKFLOW_OUTPUT_DIR,
            _full_workflow_ranges(request),
            video_config,
            _load_unloading_config(),
            _load_bag_counter_config(),
            _load_loading_counter_config(),
            exit_video_config,
            progress,
            publish_stages,
            request.stage_videos,
        )
        summary_path = Path(result.summary_json)
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        summary["summary_json"] = str(summary_path)
        summary["demo_run_id"] = EVENT_STORE.record_demo_workflow(summary)
        summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        with _state_lock:
            _full_workflow_state.update(
                status="completed", progress=1.0, stage="complete",
                message="Combined demo workflow complete",
                result=result.__dict__, summary=summary, partial=None, error=None,
            )
    except Exception as exc:
        with _state_lock:
            _full_workflow_state.update(
                status="failed", message="Combined demo workflow failed",
                partial=None, error=f"{type(exc).__name__}: {exc}",
            )


@app.get("/")
def dashboard() -> FileResponse:
    return FileResponse(FRONTEND_DIR / "index.html")


@app.get("/api/health")
def health() -> dict[str, str]:
    return {"status": "healthy"}


@app.get("/api/status")
def status() -> dict[str, Any]:
    return _state_snapshot()


@app.get("/api/unloading/status")
def unloading_status() -> dict[str, Any]:
    return _unloading_state_snapshot()


@app.get("/api/bag-counter/status")
def bag_counter_status() -> dict[str, Any]:
    return _bag_counter_state_snapshot()


@app.get("/api/loading-bay/status")
def loading_bay_status() -> dict[str, Any]:
    return _loading_state_snapshot()


@app.get("/api/exit-gate/status")
def exit_gate_status() -> dict[str, Any]:
    return _exit_state_snapshot()


@app.get("/api/full-workflow/status")
def full_workflow_status() -> dict[str, Any]:
    snapshot = _full_workflow_state_snapshot()
    if snapshot.get("summary"):
        snapshot["summary"] = _with_demo_gate_times(snapshot["summary"])
    if snapshot.get("partial"):
        snapshot["partial"] = _with_demo_gate_times(snapshot["partial"])
    return snapshot


@app.get("/api/full-workflow/runs")
def full_workflow_runs(limit: int = 20) -> list[dict[str, Any]]:
    return EVENT_STORE.list_demo_workflows(limit)


VERIFICATIONS_PATH = PROJECT_ROOT / "data" / "demo_verifications.json"
_verification_lock = Lock()


def _read_verifications() -> dict[str, Any]:
    """Operator verifications of demo stages, keyed by run start time then stage."""
    try:
        data = json.loads(VERIFICATIONS_PATH.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}


def _with_demo_gate_times(summary: dict[str, Any]) -> dict[str, Any]:
    """Add demo-clock gate times while preserving the source summary."""
    result = dict(summary)
    stages = result.get("stages") or {}
    started_value = result.get("started_at_utc")
    if started_value:
        started = datetime.fromisoformat(str(started_value).replace("Z", "+00:00"))
    else:
        completed_value = result.get("created_at_utc")
        if not completed_value:
            return result
        completed = datetime.fromisoformat(str(completed_value).replace("Z", "+00:00"))
        started = completed - timedelta(seconds=float(result.get("elapsed_seconds") or 0))
        result["started_at_utc"] = started.isoformat()

    def event_time(stage_name: str) -> str | None:
        stage = stages.get(stage_name) or {}
        stored = stage.get("demo_event_time_utc")
        if stored:
            return str(stored)
        if not stage:
            return None
        return (started + timedelta(seconds=float(stage.get("start_seconds") or 0))).isoformat()

    result["demo_gate_in_time_utc"] = event_time("entry")
    result["demo_gate_out_time_utc"] = event_time("exit")
    result["time_basis"] = "DEMO_ANALYSIS_CLOCK_PLUS_VIDEO_OFFSET"
    result["time_notice"] = (
        "Demo Gate In/Out times use the analysis start clock plus stitched-video offsets; "
        "they are not original CCTV capture timestamps."
    )
    verified = _read_verifications().get(str(result.get("started_at_utc")), {})
    if verified:
        result["stages"] = {
            name: ({**stage, "verification": verified[name]} if name in verified else stage)
            for name, stage in stages.items()
        }
    return result


@app.get("/api/full-workflow/latest")
def latest_full_workflow() -> dict[str, Any]:
    runs = [
        run for run in EVENT_STORE.list_demo_workflows(100)
        if _after_baseline(run.get("completed_at_utc"))
    ]
    if not runs:
        raise HTTPException(status_code=404, detail="No combined demo run is available")
    result = _with_demo_gate_times(runs[0]["result"])
    result["demo_run_id"] = runs[0]["id"]
    return result


@app.get("/api/loading-bay/sessions")
def loading_bay_sessions(limit: int = 100) -> list[dict[str, Any]]:
    return EVENT_STORE.list_loading_sessions(limit)


@app.patch("/api/loading-bay/sessions/{session_id}/verify")
def verify_loading_bay_session(
    session_id: int, request: LoadingVerifyRequest
) -> dict[str, Any]:
    try:
        session = EVENT_STORE.verify_loading_session(
            session_id, request.verified_count, request.notes
        )
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    if session is None:
        raise HTTPException(status_code=404, detail="Loading session not found")
    return session


OVERVIEW_VIEW_PATH = PROJECT_ROOT / "data" / "overview_view.json"


def _parse_utc(value: Any) -> datetime | None:
    try:
        parsed = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
    except (TypeError, ValueError):
        return None
    return parsed if parsed.tzinfo else parsed.replace(tzinfo=timezone.utc)


def _load_view_baseline() -> datetime | None:
    """Demo-view start time. Records before it are hidden, never deleted."""
    try:
        data = json.loads(OVERVIEW_VIEW_PATH.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return _parse_utc(data.get("baseline_utc")) if isinstance(data, dict) else None


def _save_view_baseline(value: datetime | None) -> None:
    OVERVIEW_VIEW_PATH.parent.mkdir(parents=True, exist_ok=True)
    OVERVIEW_VIEW_PATH.write_text(
        json.dumps({"baseline_utc": value.isoformat() if value else None}) + "\n",
        encoding="utf-8",
    )


_view_baseline: datetime | None = _load_view_baseline()


def _after_baseline(value: Any) -> bool:
    """True when no demo view is active, or ``value`` is at/after its start."""
    if _view_baseline is None:
        return True
    parsed = _parse_utc(value)
    return parsed is not None and parsed >= _view_baseline


def _demo_view_records(workflow: dict[str, Any]) -> tuple[list, list, list, list]:
    """Build overview source records from the finished stages of one demo run.

    Every record is marked as needing operator review, because demo counts and
    plates are vision estimates. Stages still pending or running add nothing.
    """
    stages = workflow.get("stages") or {}

    def finished(name: str) -> dict[str, Any] | None:
        stage = stages.get(name) or {}
        return (stage.get("metrics") or {}) if stage.get("status") == "COMPLETED" else None

    events: list[dict[str, Any]] = []
    exit_events: list[dict[str, Any]] = []
    sessions: list[dict[str, Any]] = []
    loading_sessions: list[dict[str, Any]] = []

    def verification(name: str) -> dict[str, Any]:
        return (stages.get(name) or {}).get("verification") or {}

    entry = finished("entry")
    entry_check = verification("entry")
    if entry is not None and (entry.get("primary_plate") or entry_check):
        events.append({
            "review_status": "CONFIRMED" if entry_check else "NEEDS_REVIEW",
            "display_plate": entry_check.get("value") or entry.get("primary_plate"),
        })
    exit_stage = finished("exit")
    exit_check = verification("exit")
    if exit_stage is not None and (exit_stage.get("primary_plate") or exit_check):
        exit_events.append({
            "review_status": "CONFIRMED" if exit_check else "NEEDS_REVIEW",
            "match_status": "UNMATCHED",
            "dwell_seconds": None, "matched_entry_event_id": None,
        })
    unloading = finished("unloading")
    counter = finished("counter")
    if unloading is not None:
        bags = counter.get("count") if counter is not None else unloading.get("estimated_bags")
        # A verified paddy count (bag counter, else unloading estimate) is the operator tally.
        bag_check = verification("counter") or verification("unloading")
        sessions.append({
            "actual_bag_count": int(bag_check["value"]) if bag_check else None,
            "vision_estimated_bag_count": int(bags or 0),
            "total_paddy_weight_kg": None,
            "active_duration_seconds": float(unloading.get("active_duration_seconds") or 0),
        })
    loading = finished("loading")
    if loading is not None:
        loading_check = verification("loading")
        count = int(loading.get("count") or 0)
        duration = float((stages.get("loading") or {}).get("duration_seconds") or 0)
        loading_sessions.append({
            "review_status": "CONFIRMED" if loading_check else "NEEDS_REVIEW",
            "verified_count": int(loading_check["value"]) if loading_check else None,
            "vision_count": count,
            "packages_per_minute": round(count * 60 / duration, 3) if count and duration > 0 else None,
        })
    return events, exit_events, sessions, loading_sessions


def _overview_data() -> dict[str, Any]:
    demo_view = _view_baseline is not None
    if demo_view:
        events, exit_events, sessions, loading_sessions = _demo_view_records(
            _available_full_workflow_summary()
        )
        demo_runs = [
            run for run in EVENT_STORE.list_demo_workflows(100)
            if _after_baseline(run.get("completed_at_utc"))
        ]
    else:
        events = EVENT_STORE.list_events(500, "ENTRY")
        exit_events = EVENT_STORE.list_exit_events(500)
        sessions = EVENT_STORE.list_unloading_sessions(500)
        loading_sessions = EVENT_STORE.list_loading_sessions(500)
        demo_runs = EVENT_STORE.list_demo_workflows(100)
    verified_bags = sum(item["actual_bag_count"] or 0 for item in sessions)
    estimated_bags = sum(
        item["vision_estimated_bag_count"] or 0
        for item in sessions
        if item["actual_bag_count"] is None
    )
    weights = [
        item["total_paddy_weight_kg"]
        for item in sessions
        if item["total_paddy_weight_kg"] is not None
    ]
    durations = [float(item["active_duration_seconds"]) for item in sessions]
    loading_rates = [
        float(item["packages_per_minute"])
        for item in loading_sessions
        if item.get("packages_per_minute") is not None
    ]
    dwell_times = [
        float(item["dwell_seconds"])
        for item in exit_events
        if item.get("dwell_seconds") is not None
    ]
    matched_entry_ids = {
        int(item["matched_entry_event_id"])
        for item in exit_events
        if item.get("matched_entry_event_id") is not None
    }
    unloading_pending = sum(item["actual_bag_count"] is None for item in sessions)
    loading_pending = sum(
        item["review_status"] == "NEEDS_REVIEW" for item in loading_sessions
    )
    gate_pending = sum(item["review_status"] == "NEEDS_REVIEW" for item in events)
    exit_pending = sum(
        item["review_status"] == "NEEDS_REVIEW" for item in exit_events
    )
    unmatched_exits = sum(item["match_status"] == "UNMATCHED" for item in exit_events)
    pending_actions = (
        gate_pending + unloading_pending + loading_pending + exit_pending + unmatched_exits
    )

    control_checks = [
        {
            "key": "gate_review",
            "label": "Gate plates confirmed",
            "complete": sum(item["review_status"] == "CONFIRMED" for item in events),
            "total": len(events),
        },
        {
            "key": "unloading_review",
            "label": "Unloading counts verified",
            "complete": sum(item["actual_bag_count"] is not None for item in sessions),
            "total": len(sessions),
        },
        {
            "key": "loading_review",
            "label": "Loading counts verified",
            "complete": sum(
                item["review_status"] == "CONFIRMED" for item in loading_sessions
            ),
            "total": len(loading_sessions),
        },
        {
            "key": "exit_review",
            "label": "Exit plates confirmed",
            "complete": sum(
                item["review_status"] == "CONFIRMED" for item in exit_events
            ),
            "total": len(exit_events),
        },
        {
            "key": "journey_match",
            "label": "Exit journeys matched",
            "complete": sum(item["match_status"] == "MATCHED" for item in exit_events),
            "total": len(exit_events),
        },
    ]
    check_total = sum(item["total"] for item in control_checks)
    check_complete = sum(item["complete"] for item in control_checks)
    # A clean demo view with nothing analysed yet reads 0%, not "100% controlled".
    empty_completion = 0.0 if demo_view else 100.0

    workflow = _available_full_workflow_summary()
    demo_stages = workflow.get("stages") or {}

    def demo_metrics(stage: str) -> dict[str, Any]:
        return (demo_stages.get(stage) or {}).get("metrics") or {}

    def demo_verified(stage: str, default: Any = None) -> Any:
        """Operator-verified value for a demo stage, else ``default``."""
        check = (demo_stages.get(stage) or {}).get("verification") or {}
        return check.get("value", default)

    demo_entry = demo_metrics("entry")
    demo_unloading = demo_metrics("unloading")
    demo_counter = demo_metrics("counter")
    demo_loading = demo_metrics("loading")
    demo_exit = demo_metrics("exit")

    result = {
        "gate_entries": len(events),
        "confirmed_entries": sum(item["review_status"] == "CONFIRMED" for item in events),
        "pending_gate_reviews": gate_pending,
        "unloading_sessions": len(sessions),
        "unloading_sessions_pending_review": unloading_pending,
        "verified_bags": verified_bags,
        "estimated_bags_pending_review": estimated_bags,
        "verified_paddy_weight_kg": round(sum(weights), 3),
        "average_unloading_seconds": (
            round(sum(durations) / len(durations), 3) if durations else 0.0
        ),
        "vehicles_on_site": max(len(events) - len(matched_entry_ids), 0),
        "average_vehicle_dwell_seconds": (
            round(sum(dwell_times) / len(dwell_times), 3) if dwell_times else None
        ),
        "latest_plate": events[0]["display_plate"] if events else None,
        "loading_sessions": len(loading_sessions),
        "loading_sessions_pending_review": loading_pending,
        "verified_loaded_packages": sum(
            item["verified_count"] or 0 for item in loading_sessions
        ),
        "estimated_loaded_packages": sum(
            item["vision_count"]
            for item in loading_sessions
            if item["verified_count"] is None
        ),
        "average_loading_packages_per_minute": (
            round(sum(loading_rates) / len(loading_rates), 3) if loading_rates else None
        ),
        "exit_events": len(exit_events),
        "confirmed_exits": sum(
            item["review_status"] == "CONFIRMED" for item in exit_events
        ),
        "matched_exits": sum(item["match_status"] == "MATCHED" for item in exit_events),
        "unmatched_exits": unmatched_exits,
        "pending_exit_reviews": exit_pending,
        "demo_workflow_runs": len(demo_runs),
        "pending_actions": pending_actions,
        "control_completion_percent": (
            round(check_complete * 100 / check_total, 1) if check_total else empty_completion
        ),
        "view": {
            "mode": "DEMO" if demo_view else "SAVED_RECORDS",
            "baseline_utc": _view_baseline.isoformat() if _view_baseline else None,
        },
        "control_checks": control_checks,
        "process_flow": [
            {"key": "entry", "label": "Gate entries", "value": len(events)},
            {"key": "unloading", "label": "Unloading sessions", "value": len(sessions)},
            {
                "key": "inward",
                "label": "Counts verified",
                "value": sum(item["actual_bag_count"] is not None for item in sessions),
            },
            {"key": "loading", "label": "Loading sessions", "value": len(loading_sessions)},
            {"key": "exit", "label": "Exit events", "value": len(exit_events)},
        ],
        "latest_demo": {
            "available": bool(demo_stages),
            "status": workflow.get("status"),
            "stage_status": {
                name: (stage or {}).get("status") for name, stage in demo_stages.items()
            },
            "completed_stages": sum(
                (stage or {}).get("status") == "COMPLETED"
                for stage in demo_stages.values()
            ),
            "entry_plate": demo_verified("entry") or demo_entry.get("primary_plate"),
            "unloading_seconds": demo_unloading.get("active_duration_seconds"),
            "peak_workers": demo_unloading.get("peak_workers"),
            "paddy_count": demo_verified("counter", demo_counter.get("count")),
            "paddy_confidence": demo_counter.get("confidence"),
            "loading_count": demo_verified("loading", demo_loading.get("count")),
            "loading_label": demo_loading.get("object_label"),
            "loading_confidence": demo_loading.get("confidence"),
            "exit_plate": demo_verified("exit") or demo_exit.get("primary_plate"),
            "requires_operator_verification": bool(
                demo_counter.get("requires_operator_verification")
                or demo_loading.get("requires_operator_verification")
            ),
        },
    }
    return result


@app.get("/api/overview")
def overview() -> dict[str, Any]:
    return _overview_data()


@app.post("/api/overview/reset")
def reset_overview() -> dict[str, Any]:
    """Start a clean demo view: every Overview value reads 0 until a video is analysed.

    Nothing is deleted. Saved records come back with ``/api/overview/restore``.
    """
    global _view_baseline
    with _state_lock:
        if _any_analysis_running():
            raise HTTPException(status_code=409, detail="Wait for the current analysis to finish")
        _view_baseline = datetime.now(timezone.utc)
        _save_view_baseline(_view_baseline)
        _full_workflow_state.update(
            status="idle", progress=0.0, stage="idle",
            message="Ready to analyze the combined demo video",
            result=None, summary=None, partial=None, error=None, started_at_utc=None,
        )
    return _overview_data()


@app.post("/api/overview/restore")
def restore_overview() -> dict[str, Any]:
    """Leave the demo view and show all saved records again."""
    global _view_baseline
    with _state_lock:
        _view_baseline = None
        _save_view_baseline(None)
    return _overview_data()


@app.get("/api/inward-receipts")
def inward_receipts() -> list[dict[str, Any]]:
    receipts: list[dict[str, Any]] = []
    for session in EVENT_STORE.list_unloading_sessions(500):
        ready = (
            session["actual_bag_count"] is not None
            and session.get("gate_review_status") == "CONFIRMED"
        )
        receipts.append(
            {
                "receipt_number": f"RM-{int(session['id']):05d}",
                "session_id": session["id"],
                "gate_event_id": session["gate_event_id"],
                "plate": session["display_plate"],
                "bag_count": (
                    session["actual_bag_count"]
                    if session["actual_bag_count"] is not None
                    else session["vision_estimated_bag_count"]
                ),
                "count_verified": session["actual_bag_count"] is not None,
                "total_weight_kg": session["total_paddy_weight_kg"],
                "unloading_seconds": session["active_duration_seconds"],
                "recorded_at_utc": session["created_at_utc"],
                "status": "READY" if ready else "ACTION_REQUIRED",
            }
        )
    return receipts


def _owner_chat_intent(raw_message: str) -> str:
    """Route common owner questions without fragile substring matching."""
    message = raw_message.strip().lower()
    tokens = set(re.findall(r"[a-z0-9]+", message))

    def has_word(*values: str) -> bool:
        return any(value in tokens for value in values)

    def has_text(*values: str) -> bool:
        return any(value in message for value in values)

    greeting = has_word(
        "hello", "hlo", "hllo", "helo", "hi", "hii", "hai", "hey", "vanakkam"
    ) or has_text("வணக்கம்", "good morning", "good afternoon", "good evening")
    pending = has_word("pending", "review", "verify", "verification", "action") or has_text("நிலுவ")
    entry = has_word("entry", "entries", "arrive", "arrival", "incoming", "inbound") or has_text("in gate", "நுழைவு")
    exit_stage = has_word("exit", "depart", "departure", "outgoing", "outbound") or has_text("out gate", "வெளியே")
    vehicle = has_word("vehicle", "vechicle", "vehical", "plate", "number", "registration") or has_text("வாகன", "வண்டி")
    unloading = has_word("unload", "unloading", "worker", "workers", "labour", "labor") or has_text("இறக்க", "பணியாளர்")
    loading = has_word("loading", "loaded", "load", "dispatch", "shipment", "package", "packages", "carton", "cartons") or has_text("ஏற்ற")
    bags = has_word("bag", "bags", "sack", "sacks", "counter", "cont", "paddy") or has_text("மூட்டை", "நெல்")
    weight = has_word("weight", "weigh", "kg", "kgs", "kilogram", "ton", "tons") or has_text("எடை")
    sessions = has_word("session", "sessions", "records", "record")
    confidence = has_word("confidence", "accuracy", "accurate", "reliable", "quality")
    difference = has_word("why", "difference", "different", "compare", "mismatch")
    summary = has_word("summary", "demo", "overall", "result", "results", "status", "complete") or has_text("full workflow", "combined video")

    if greeting and len(tokens) <= 3:
        return "greeting"
    if pending:
        return "pending"
    if difference and unloading and bags:
        return "count_difference"
    if entry and exit_stage:
        return "entry_exit"
    if exit_stage:
        return "exit"
    if entry or (vehicle and has_word("latest", "current", "entry", "incoming")):
        return "entry"
    if unloading:
        return "unloading"
    if loading:
        return "loading"
    if weight:
        return "weight"
    if sessions:
        return "sessions"
    if bags:
        return "bags"
    if vehicle:
        return "entry"
    if confidence:
        return "confidence"
    if summary:
        return "summary"
    return "unknown"


def _owner_chat_suggestions(intent: str) -> list[str]:
    suggestions = {
        "summary": ["How many bags were counted?", "What are the entry and exit plates?", "What needs review?"],
        "bags": ["Why are unloading and counter counts different?", "How many packages were loaded?", "What needs review?"],
        "unloading": ["How many workers were there?", "Why are unloading and counter counts different?", "What is the total weight?"],
        "loading": ["How long did loading take?", "What is the loading confidence?", "What needs review?"],
        "entry": ["What is the exit plate?", "Give me the complete status", "What needs review?"],
        "exit": ["What is the entry plate?", "How many exit events are unmatched?", "Give me the complete status"],
        "pending": ["Give me the complete status", "How many bags were counted?", "What is the total weight?"],
        "greeting": ["Give me the complete status", "What time did the vehicle enter?", "How many bags were counted?"],
    }
    return suggestions.get(intent, [
        "Give me the complete status",
        "How many bags were counted?",
        "What are the entry and exit plates?",
    ])


@app.post("/api/owner-chat")
def owner_chat(request: OwnerChatRequest) -> dict[str, Any]:
    message = request.message.strip().lower()
    data = _overview_data()
    workflow = _available_full_workflow_summary()
    stages = workflow.get("stages") or {}
    entry = (stages.get("entry") or {}).get("metrics") or {}
    unloading = (stages.get("unloading") or {}).get("metrics") or {}
    counter = (stages.get("counter") or {}).get("metrics") or {}
    loading = (stages.get("loading") or {}).get("metrics") or {}
    exit_stage = (stages.get("exit") or {}).get("metrics") or {}
    has_demo = bool(stages)
    loading_count = int(loading.get("count") or 0)
    loading_label = str(loading.get("object_label") or "package").lower()
    if loading_count != 1 and not loading_label.endswith("s"):
        loading_label += "s"
    intent = _owner_chat_intent(message)

    def quantity(value: int, singular: str, plural: str | None = None) -> str:
        return f"{value} {singular if value == 1 else (plural or singular + 's')}"

    def demo_clock(value: str | None) -> str:
        if not value:
            return "unavailable"
        parsed = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
        ist = parsed.astimezone(timezone(timedelta(hours=5, minutes=30)))
        return ist.strftime("%d %b %Y, %I:%M:%S %p IST")

    gate_in_time = demo_clock(workflow.get("demo_gate_in_time_utc"))
    gate_out_time = demo_clock(workflow.get("demo_gate_out_time_utc"))

    if intent == "greeting":
        answer = (
            "Vanakkam! I can explain the latest five-stage demo and local mill records. "
            "Ask about entry or exit plates, unloading time, workers, paddy bags, loaded "
            "packages, weight, sessions, or pending reviews."
        )
    elif intent == "pending":
        answer = (
            f"Pending gate reviews: {data['pending_gate_reviews']}. "
            f"Inbound bag estimates awaiting verification: {data['estimated_bags_pending_review']}. "
            f"Loading sessions awaiting verification: {data['loading_sessions_pending_review']}. "
            f"Exit events awaiting review: {data['pending_exit_reviews']}. "
            "The latest demo paddy and loading counts are also vision estimates and require "
            "operator confirmation."
        )
    elif intent == "count_difference":
        answer = (
            f"These are two different measurements:\n"
            f"• Unloading estimate: {unloading.get('estimated_bags') or 0} motion cycles "
            f"({unloading.get('count_confidence') or 'review required'} confidence).\n"
            f"• Paddy counter: {counter.get('count') or 0} separated line crossings "
            f"({counter.get('confidence') or 'review required'} confidence).\n"
            "They come from different stages and methods, so they should not be treated as the "
            "same count. The operator-verified count is the final KPI."
        )
    elif intent == "summary":
        if has_demo:
            answer = (
                "Latest Full Demo — all five stages completed:\n"
                f"• Gate In: {gate_in_time}\n"
                f"• Entry plate: {entry.get('primary_plate') or 'not detected'}\n"
                f"• Unloading: {float(unloading.get('active_duration_seconds') or 0):.1f} seconds, "
                f"peak {unloading.get('peak_workers') or 0} workers\n"
                f"• Paddy counter: {counter.get('count') or 0} bags\n"
                f"• Loading: {loading_count} {loading_label}\n"
                f"• Exit plate: {exit_stage.get('primary_plate') or 'not detected'}\n"
                f"• Gate Out: {gate_out_time}"
            )
        else:
            answer = "No completed Full Demo result is available yet. Run Analyze Complete Demo first."
    elif intent == "entry_exit":
        answer = (
            f"Latest demo entry plate: {entry.get('primary_plate') or 'not detected'}. "
            f"Gate In: {gate_in_time}. "
            f"Latest demo exit plate: {exit_stage.get('primary_plate') or 'not detected'}. "
            f"Gate Out: {gate_out_time}. "
            "The stitched demo uses different vehicles, so these are not presented as one journey."
        )
    elif intent == "bags":
        answer = (
            f"Latest demo paddy counter: {counter.get('count') or 0} bags "
            f"({counter.get('confidence') or 'review required'} confidence). Latest loading "
            f"count: {loading_count} {loading_label} "
            f"({loading.get('confidence') or 'review required'} confidence). These vision counts "
            "require operator verification."
        )
    elif intent == "unloading":
        answer = (
            f"Latest demo unloading activity lasted {float(unloading.get('active_duration_seconds') or 0):.1f} "
            f"seconds. Peak workers: {unloading.get('peak_workers') or 0}; average visible workers: "
            f"{float(unloading.get('average_workers') or 0):.1f}; motion-based bag estimate: "
            f"{unloading.get('estimated_bags') or 0} ({unloading.get('count_confidence') or 'review required'} confidence)."
        )
    elif intent == "loading":
        loading_stage_data = stages.get("loading") or {}
        loading_duration = float(loading_stage_data.get("duration_seconds") or 0)
        events = loading.get("events") or []
        last_crossing = float(events[-1].get("timestamp_seconds") or 0) if events else 0
        answer = (
            f"Latest demo loading count: {loading_count} "
            f"{loading_label}, confidence "
            f"{loading.get('confidence') or 'review required'}, direction "
            f"{loading.get('direction') or 'camera calibrated'}. The loading video segment is "
            f"{loading_duration:.1f} seconds; the last detected crossing is at {last_crossing:.1f} seconds. "
            "Production loading sessions: "
            f"{data['loading_sessions']}; pending review: {data['loading_sessions_pending_review']}."
        )
    elif intent == "exit":
        answer = (
            f"Latest demo exit plate: {exit_stage.get('primary_plate') or 'not detected'} "
            f"({exit_stage.get('primary_plate_status') or 'review required'}), target view "
            f"{exit_stage.get('target_view') or 'camera calibrated'}. Demo Gate Out: "
            f"{gate_out_time}. Production exit events: "
            f"{data['exit_events']}; confirmed: {data['confirmed_exits']}; unmatched: "
            f"{data['unmatched_exits']}."
        )
    elif intent == "entry":
        answer = (
            f"Latest demo entry plate: {entry.get('primary_plate') or 'not detected'} "
            f"({entry.get('primary_plate_status') or 'review required'}). Demo Gate In: "
            f"{gate_in_time}. Production gate entries: "
            f"{data['gate_entries']}; confirmed: {data['confirmed_entries']}; latest stored plate: "
            f"{data['latest_plate'] or 'none'}."
        )
    elif intent == "weight":
        answer = (
            f"Verified inward paddy weight is {data['verified_paddy_weight_kg']:.1f} kg. "
            "Weight is calculated only where an operator has verified bag count and bag weight."
        )
    elif intent == "sessions":
        answer = (
            "Stored operational sessions: "
            f"{quantity(data['gate_entries'], 'gate entry', 'gate entries')}, "
            f"{quantity(data['unloading_sessions'], 'unloading session')}, "
            f"{quantity(data['loading_sessions'], 'loading session')}, "
            f"{quantity(data['exit_events'], 'exit event')}, and "
            f"{quantity(data['demo_workflow_runs'], 'Full Demo run')}."
        )
    elif intent == "confidence":
        answer = (
            f"Latest demo confidence: paddy counter {counter.get('confidence') or 'not available'}, "
            f"loading counter {loading.get('confidence') or 'not available'}, and unloading bag "
            f"estimate {unloading.get('count_confidence') or 'not available'}. Entry plate status is "
            f"{entry.get('primary_plate_status') or 'not available'}; exit plate status is "
            f"{exit_stage.get('primary_plate_status') or 'not available'}. Vision estimates still "
            "require operator review."
        )
    else:
        answer = (
            "I do not have that information in the local workflow database. I can answer about "
            "the latest demo, entry and exit plates, paddy or loading counts, unloading time and "
            "workers, verified weight, sessions, and pending reviews."
        )
    return {
        "answer": answer,
        "data": data,
        "demo_available": has_demo,
        "intent": intent,
        "suggestions": _owner_chat_suggestions(intent),
        "source": "local_workflow_database_and_latest_demo",
    }


@app.get("/api/unloading/sessions")
def unloading_sessions(limit: int = 100) -> list[dict[str, Any]]:
    return EVENT_STORE.list_unloading_sessions(limit)


@app.patch("/api/unloading/sessions/{session_id}/kpis")
def update_unloading_kpis(
    session_id: int, request: UnloadingKpiRequest
) -> dict[str, Any]:
    try:
        session = EVENT_STORE.update_unloading_kpis(
            session_id,
            request.actual_bag_count,
            request.expected_bag_count,
            request.bag_weight_kg,
            request.notes,
        )
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    if session is None:
        raise HTTPException(status_code=404, detail="Unloading session not found")

    summary_path = Path(session["summary_json"])
    if summary_path.is_file():
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        summary["verified_kpis"] = {
            "actual_bag_count": session["actual_bag_count"],
            "expected_bag_count": session["expected_bag_count"],
            "bag_weight_kg": session["bag_weight_kg"],
            "bags_per_minute": session["bags_per_minute"],
            "seconds_per_bag": session["seconds_per_bag"],
            "total_paddy_weight_kg": session["total_paddy_weight_kg"],
            "bag_variance": session["bag_variance"],
            "bag_completion_percent": session["bag_completion_percent"],
            "bags_per_worker_hour": session["bags_per_worker_hour"],
            "count_method": session["count_method"],
            "notes": session["kpi_notes"],
            "reviewed_at_utc": session["kpi_reviewed_at_utc"],
        }
        summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return session


@app.get("/api/gate-events")
def gate_events(limit: int = 100) -> list[dict[str, Any]]:
    return EVENT_STORE.list_events(limit, "ENTRY")


@app.get("/api/exit-gate/events")
def exit_gate_events(limit: int = 100) -> list[dict[str, Any]]:
    return EVENT_STORE.list_exit_events(limit)


@app.patch("/api/exit-gate/events/{event_id}")
def review_exit_gate_event(
    event_id: int, request: ExitReviewRequest
) -> dict[str, Any]:
    current = EVENT_STORE.get_event(event_id)
    if current is None or current["event_type"] != "EXIT":
        raise HTTPException(status_code=404, detail="Exit event not found")
    corrected = request.corrected_plate
    if request.review_status.strip().upper() == "CONFIRMED":
        validation = validate_indian_plate(corrected or current["detected_plate"])
        if not validation.is_valid:
            raise HTTPException(
                status_code=422,
                detail="Confirmed plate must match a supported Indian registration format",
            )
        corrected = validation.normalized_text
    try:
        event = EVENT_STORE.review_exit_event(
            event_id, request.review_status, corrected, request.notes
        )
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    if event is None:
        raise HTTPException(status_code=404, detail="Exit event not found")
    return event


@app.patch("/api/gate-events/{event_id}")
def review_gate_event(event_id: int, request: ReviewRequest) -> dict[str, Any]:
    current = EVENT_STORE.get_event(event_id)
    if current is None:
        raise HTTPException(status_code=404, detail="Gate event not found")
    corrected = request.corrected_plate
    if request.review_status.strip().upper() == "CONFIRMED":
        candidate = corrected or current["detected_plate"]
        validation = validate_indian_plate(candidate)
        if not validation.is_valid:
            raise HTTPException(
                status_code=422,
                detail="Confirmed plate must match a supported Indian registration format",
            )
        corrected = validation.normalized_text
    try:
        event = EVENT_STORE.review_event(event_id, request.review_status, corrected)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    if event is None:
        raise HTTPException(status_code=404, detail="Gate event not found")
    return event


@app.get("/api/gate-events/{event_id}/evidence")
def gate_event_evidence(event_id: int) -> FileResponse:
    event = EVENT_STORE.get_event(event_id)
    if event is None:
        raise HTTPException(status_code=404, detail="Gate event not found")
    value = event.get("evidence_path")
    evidence = Path(value) if value else None
    if evidence is None or not evidence.is_file():
        raise HTTPException(status_code=404, detail="Evidence image is unavailable")
    return FileResponse(evidence, media_type="image/jpeg", filename=evidence.name)


async def _receive_mp4_upload(
    request: Request, fallback_stem: str
) -> tuple[str, Path, int]:
    """Stream an uploaded MP4 to ``UPLOAD_DIR``; return (name, path, size).

    Validates the extension, size limit and that OpenCV can read the video.
    The stored name is content-hashed, so re-uploading the same file reuses it.
    """
    encoded_name = request.headers.get("x-file-name", "")
    original_name = Path(unquote(encoded_name)).name
    if not original_name or Path(original_name).suffix.lower() != ".mp4":
        raise HTTPException(status_code=415, detail="Select an MP4 video file")

    content_length = request.headers.get("content-length")
    if content_length and int(content_length) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail="Video exceeds the 500 MB upload limit")

    safe_stem = re.sub(r"[^A-Za-z0-9_-]+", "_", Path(original_name).stem).strip("_")
    safe_stem = safe_stem[:80] or fallback_stem
    UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
    temporary = UPLOAD_DIR / f".{uuid4().hex}.upload"
    written = 0
    digest = hashlib.sha256()
    try:
        with temporary.open("wb") as handle:
            async for chunk in request.stream():
                written += len(chunk)
                if written > MAX_UPLOAD_BYTES:
                    raise HTTPException(status_code=413, detail="Video exceeds the 500 MB upload limit")
                handle.write(chunk)
                digest.update(chunk)
        if written == 0:
            raise HTTPException(status_code=400, detail="The selected video is empty")

        capture = cv2.VideoCapture(str(temporary))
        valid_video = capture.isOpened() and int(capture.get(cv2.CAP_PROP_FRAME_COUNT)) > 0
        capture.release()
        if not valid_video:
            raise HTTPException(status_code=422, detail="The uploaded file is not a readable MP4 video")

        destination = UPLOAD_DIR / f"{safe_stem}_{digest.hexdigest()[:12]}.mp4"
        if destination.exists():
            temporary.unlink()
        else:
            temporary.replace(destination)
    except Exception:
        temporary.unlink(missing_ok=True)
        raise
    return original_name, destination, written


@app.post("/api/videos/upload", status_code=201)
async def upload_video(request: Request) -> dict[str, Any]:
    with _state_lock:
        if _state["status"] == "running":
            raise HTTPException(status_code=409, detail="Wait for the current analysis to finish")

    original_name, destination, written = await _receive_mp4_upload(request, "entry_video")

    with _state_lock:
        _state.update(
            status="idle", progress=0.0, message=f"Video ready: {original_name}",
            video_path=str(destination), result=None, summary=None, error=None,
        )
    return {
        "filename": original_name,
        "video_path": str(destination),
        "size_bytes": written,
    }


@app.post("/api/full-workflow/upload", status_code=201)
async def upload_full_workflow_video(request: Request) -> dict[str, Any]:
    """Upload a stitched demo video or one per-stage clip for the Full Demo."""
    with _state_lock:
        if _any_analysis_running():
            raise HTTPException(status_code=409, detail="Wait for the current analysis to finish")

    original_name, destination, written = await _receive_mp4_upload(request, "demo_video")

    capture = cv2.VideoCapture(str(destination))
    fps = float(capture.get(cv2.CAP_PROP_FPS) or 0)
    frames = int(capture.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
    height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
    capture.release()
    if fps <= 0 or frames <= 0:
        raise HTTPException(status_code=422, detail="The video has no usable duration")
    return {
        "filename": original_name,
        "video_path": str(destination),
        "size_bytes": written,
        "duration_seconds": round(frames / fps, 3),
        "width": width,
        "height": height,
    }


@app.post("/api/analyze", status_code=202)
def start_analysis(request: AnalysisRequest) -> dict[str, str]:
    video_path = Path(request.video_path).expanduser().resolve()
    if not video_path.is_file():
        raise HTTPException(status_code=404, detail=f"Video not found: {video_path}")
    with _state_lock:
        if _any_analysis_running():
            raise HTTPException(status_code=409, detail="Another GPU analysis is already running")
        _state.update(
            status="running", progress=0.0, message="Starting analysis",
            video_path=str(video_path), result=None, summary=None, error=None,
        )
    request.video_path = str(video_path)
    Thread(target=_run_analysis, args=(request,), daemon=True, name="gate-anpr-analysis").start()
    return {"status": "started"}


@app.post("/api/unloading/analyze", status_code=202)
def start_unloading_analysis(request: UnloadingRequest) -> dict[str, str]:
    video_path = Path(request.video_path).expanduser().resolve()
    if not video_path.is_file():
        raise HTTPException(status_code=404, detail=f"Unloading video not found: {video_path}")
    mode = request.unloading_mode.strip().upper()
    if mode not in {"MANUAL", "CONVEYOR", "OTHER"}:
        raise HTTPException(status_code=422, detail="Mode must be MANUAL, CONVEYOR, or OTHER")
    if EVENT_STORE.get_event(request.gate_event_id) is None:
        raise HTTPException(status_code=404, detail="Selected Gate Entry was not found")
    with _state_lock:
        if _any_analysis_running():
            raise HTTPException(status_code=409, detail="Another GPU analysis is already running")
        _unloading_state.update(
            status="running", progress=0.0, message="Starting paddy unloading analysis",
            video_path=str(video_path), gate_event_id=request.gate_event_id,
            result=None, summary=None, error=None,
        )
    request.video_path = str(video_path)
    request.unloading_mode = mode
    Thread(
        target=_run_unloading_analysis,
        args=(request,),
        daemon=True,
        name="paddy-unloading-analysis",
    ).start()
    return {"status": "started"}


@app.post("/api/bag-counter/analyze", status_code=202)
def start_bag_counter(request: BagCounterRequest) -> dict[str, str]:
    video_path = Path(request.video_path).expanduser().resolve()
    if not video_path.is_file():
        raise HTTPException(status_code=404, detail=f"Counter video not found: {video_path}")
    if EVENT_STORE.get_unloading_session(request.unloading_session_id) is None:
        raise HTTPException(status_code=404, detail="Selected unloading session was not found")
    with _state_lock:
        if _any_analysis_running():
            raise HTTPException(status_code=409, detail="Another analysis is already running")
        _bag_counter_state.update(
            status="running", progress=0.0, message="Starting conveyor bag counter",
            video_path=str(video_path),
            unloading_session_id=request.unloading_session_id,
            result=None, summary=None, error=None,
        )
    request.video_path = str(video_path)
    Thread(
        target=_run_bag_counter,
        args=(request,),
        daemon=True,
        name="conveyor-bag-counter",
    ).start()
    return {"status": "started"}


@app.post("/api/loading-bay/analyze", status_code=202)
def start_loading_bay(request: LoadingBayRequest) -> dict[str, str]:
    video_path = Path(request.video_path).expanduser().resolve()
    if not video_path.is_file():
        raise HTTPException(status_code=404, detail=f"Loading video not found: {video_path}")
    plate_validation = validate_indian_plate(request.vehicle_plate)
    if not plate_validation.is_valid:
        raise HTTPException(
            status_code=422,
            detail="Vehicle plate must match a supported Indian registration format",
        )
    request.vehicle_plate = plate_validation.normalized_text
    request.dispatch_order = request.dispatch_order.strip().upper()
    request.product_name = request.product_name.strip()
    if request.customer_name is not None:
        request.customer_name = request.customer_name.strip() or None
    with _state_lock:
        if _any_analysis_running():
            raise HTTPException(status_code=409, detail="Another analysis is already running")
        _loading_state.update(
            status="running", progress=0.0, message="Starting Loading Bay analysis",
            video_path=str(video_path), result=None, summary=None, error=None,
        )
    request.video_path = str(video_path)
    Thread(
        target=_run_loading_bay,
        args=(request,),
        daemon=True,
        name="loading-bay-analysis",
    ).start()
    return {"status": "started"}


@app.post("/api/exit-gate/analyze", status_code=202)
def start_exit_gate_analysis(request: ExitAnalysisRequest) -> dict[str, str]:
    video_path = Path(request.video_path).expanduser().resolve()
    if not video_path.is_file():
        raise HTTPException(status_code=404, detail=f"Exit video not found: {video_path}")
    with _state_lock:
        if _any_analysis_running():
            raise HTTPException(status_code=409, detail="Another GPU analysis is already running")
        _exit_state.update(
            status="running", progress=0.0, message="Starting Exit Gate analysis",
            video_path=str(video_path), result=None, summary=None, error=None,
        )
    request.video_path = str(video_path)
    Thread(
        target=_run_exit_analysis,
        args=(request,),
        daemon=True,
        name="exit-gate-anpr-analysis",
    ).start()
    return {"status": "started"}


@app.post("/api/full-workflow/analyze", status_code=202)
def start_full_workflow(request: FullWorkflowRequest) -> dict[str, str]:
    if request.stage_videos:
        missing = [name for name in STAGE_ORDER if not request.stage_videos.get(name)]
        if missing:
            raise HTTPException(
                status_code=422, detail=f"Upload a clip for: {', '.join(missing)}"
            )
        upload_root = UPLOAD_DIR.resolve()
        clips: dict[str, str] = {}
        for name in STAGE_ORDER:
            clip = Path(request.stage_videos[name]).expanduser().resolve()
            if upload_root not in clip.parents or not clip.is_file():
                raise HTTPException(
                    status_code=404, detail=f"{name.title()} clip is not an uploaded video"
                )
            clips[name] = str(clip)
        request.stage_videos = clips
        video_path = Path(clips["entry"])
    else:
        video_path = Path(request.video_path).expanduser().resolve()
        if not video_path.is_file():
            raise HTTPException(status_code=404, detail=f"Combined video not found: {video_path}")
        ranges = _full_workflow_ranges(request)
        for index, stage in enumerate(ranges):
            if stage.end_seconds <= stage.start_seconds:
                raise HTTPException(status_code=422, detail=f"Invalid range for {stage.name}")
            if index and stage.start_seconds + 0.05 < ranges[index - 1].end_seconds:
                raise HTTPException(
                    status_code=422, detail=f"{stage.name.title()} overlaps the previous stage"
                )
    with _state_lock:
        if _any_analysis_running():
            raise HTTPException(status_code=409, detail="Another analysis is already running")
        _full_workflow_state.update(
            status="running", progress=0.0, stage="preparing",
            message="Preparing combined demo workflow", video_path=str(video_path),
            result=None, summary=None, partial=None,
            started_at_utc=datetime.now(timezone.utc).isoformat(), error=None,
        )
    request.video_path = str(video_path)
    Thread(
        target=_run_full_workflow,
        args=(request,),
        daemon=True,
        name="full-demo-workflow-analysis",
    ).start()
    return {"status": "started"}


class StageVerifyRequest(BaseModel):
    action: str  # VERIFY (accept as detected), EDIT (enter a corrected value) or UNDO
    value: str | int | None = None


@app.patch("/api/full-workflow/stage/{stage_name}/verify")
def verify_workflow_stage(stage_name: str, request: StageVerifyRequest) -> dict[str, Any]:
    """Operator verification of one Full Demo stage. Feeds the Overview's verification health."""
    name = stage_name.strip().lower()
    if name not in STAGE_ORDER:
        raise HTTPException(status_code=404, detail="Unknown workflow stage")
    action = request.action.strip().upper()
    if action not in {"VERIFY", "EDIT", "UNDO"}:
        raise HTTPException(status_code=422, detail="Action must be VERIFY, EDIT or UNDO")
    workflow = _available_full_workflow_summary()
    run_key = workflow.get("started_at_utc")
    stage = (workflow.get("stages") or {}).get(name) or {}
    if not run_key or stage.get("status") != "COMPLETED":
        raise HTTPException(status_code=409, detail="The stage must finish before it can be verified")

    is_plate = name in {"entry", "exit"}
    metrics = stage.get("metrics") or {}
    detected = (
        metrics.get("primary_plate") if is_plate
        else metrics.get("estimated_bags") if name == "unloading" else metrics.get("count")
    )
    record: dict[str, Any] | None = None
    if action != "UNDO":
        if action == "EDIT":
            if request.value is None or str(request.value).strip() == "":
                raise HTTPException(status_code=422, detail="Enter the corrected value")
            if is_plate:
                value: Any = re.sub(r"[^A-Za-z0-9]", "", str(request.value)).upper()
                if not 4 <= len(value) <= 12:
                    raise HTTPException(status_code=422, detail="Enter a plate of 4 to 12 letters or digits")
            else:
                try:
                    value = int(str(request.value).strip())
                except ValueError:
                    raise HTTPException(status_code=422, detail="Enter a whole number") from None
                if not 0 <= value <= 100000:
                    raise HTTPException(status_code=422, detail="Enter a count between 0 and 100000")
        else:
            if detected is None:
                raise HTTPException(status_code=422, detail="Nothing was detected to verify; use Edit to enter the value")
            value = detected
        record = {
            "status": "VERIFIED",
            "action": action,
            "kind": "plate" if is_plate else "count",
            "detected_value": detected,
            "value": value,
            "edited": str(value) != str(detected),
            "verified_at_utc": datetime.now(timezone.utc).isoformat(),
        }
    with _verification_lock:
        data = _read_verifications()
        run = data.setdefault(str(run_key), {})
        if record is None:
            run.pop(name, None)
        else:
            run[name] = record
        VERIFICATIONS_PATH.parent.mkdir(parents=True, exist_ok=True)
        VERIFICATIONS_PATH.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    return {"stage": name, "verification": record}


@app.get("/media/input")
def input_video() -> FileResponse:
    path = Path(_state_snapshot()["video_path"])
    if not path.is_file():
        raise HTTPException(status_code=404, detail="Input video is unavailable")
    return FileResponse(path, media_type="video/mp4", filename=path.name)


@app.get("/media/unloading/input")
def unloading_input_video() -> FileResponse:
    path = Path(_unloading_state_snapshot()["video_path"])
    if not path.is_file():
        raise HTTPException(status_code=404, detail="Unloading input video is unavailable")
    return FileResponse(path, media_type="video/mp4", filename=path.name)


@app.get("/media/bag-counter/input")
def bag_counter_input_video() -> FileResponse:
    path = Path(_bag_counter_state_snapshot()["video_path"])
    if not path.is_file():
        raise HTTPException(status_code=404, detail="Counter input video is unavailable")
    return FileResponse(path, media_type="video/mp4", filename=path.name)


@app.get("/media/loading-bay/input")
def loading_bay_input_video() -> FileResponse:
    path = Path(_loading_state_snapshot()["video_path"])
    if not path.is_file():
        raise HTTPException(status_code=404, detail="Loading Bay input video is unavailable")
    return FileResponse(path, media_type="video/mp4", filename=path.name)


@app.get("/media/exit-gate/input")
def exit_gate_input_video() -> FileResponse:
    path = Path(_exit_state_snapshot()["video_path"])
    if not path.is_file():
        raise HTTPException(status_code=404, detail="Exit Gate input video is unavailable")
    return FileResponse(path, media_type="video/mp4", filename=path.name)


@app.get("/media/full-workflow/input")
def full_workflow_input_video() -> FileResponse:
    path = Path(_full_workflow_state_snapshot()["video_path"])
    if not path.is_file():
        raise HTTPException(status_code=404, detail="Combined workflow video is unavailable")
    return FileResponse(path, media_type="video/mp4", filename=path.name)


def _available_full_workflow_summary() -> dict[str, Any]:
    state = _full_workflow_state_snapshot()
    summary = state.get("summary") or {}
    if summary and _after_baseline(summary.get("created_at_utc")):
        return _with_demo_gate_times(summary)
    if state.get("status") == "running" and state.get("partial"):
        # A run is in progress: show its finished stages instead of the old run.
        return _with_demo_gate_times(state["partial"])
    runs = [
        run for run in EVENT_STORE.list_demo_workflows(1 if _view_baseline is None else 100)
        if _after_baseline(run.get("completed_at_utc"))
    ]
    return _with_demo_gate_times(runs[0]["result"]) if runs else {}


@app.get("/media/full-workflow/stage/{stage_name}")
def full_workflow_stage_video(stage_name: str) -> FileResponse:
    normalized = stage_name.strip().lower()
    if normalized not in STAGE_ORDER:
        raise HTTPException(status_code=404, detail="Unknown workflow stage")
    summary = _available_full_workflow_summary()
    stage = (summary.get("stages") or {}).get(normalized) or {}
    value = stage.get("output_video") or stage.get("segment_video")
    path = Path(value) if value else None
    if path is None or not path.is_file():
        raise HTTPException(status_code=404, detail=f"{normalized.title()} output is unavailable")
    return FileResponse(path, media_type="video/mp4", filename=path.name)


@app.get("/api/full-workflow/stage/{stage_name}/evidence")
def full_workflow_stage_evidence(stage_name: str, event: int = 1) -> FileResponse:
    normalized = stage_name.strip().lower()
    if normalized not in STAGE_ORDER:
        raise HTTPException(status_code=404, detail="Unknown workflow stage")
    workflow = _available_full_workflow_summary()
    stage = (workflow.get("stages") or {}).get(normalized) or {}
    evidence_value: str | None = None
    if normalized == "unloading":
        evidence_value = stage.get("evidence_path")
    else:
        summary_value = stage.get("summary_json")
        summary_path = Path(summary_value) if summary_value else None
        if summary_path and summary_path.is_file():
            details = json.loads(summary_path.read_text(encoding="utf-8"))
            if normalized in {"counter", "loading"}:
                events = details.get("events") or []
                index = max(1, int(event)) - 1
                if index < len(events):
                    evidence_value = events[index].get("evidence_path")
            else:
                vehicles = details.get("vehicles") or []
                ranked = sorted(
                    vehicles,
                    key=lambda item: (
                        bool(item.get("accepted")),
                        int(item.get("vote_count", 0)),
                        float(item.get("mean_ocr_confidence", 0.0)),
                    ),
                    reverse=True,
                )
                evidence_value = ranked[0].get("best_crop_path") if ranked else None
    evidence = Path(evidence_value) if evidence_value else None
    if evidence is None or not evidence.is_file():
        raise HTTPException(status_code=404, detail="Stage evidence image is unavailable")
    return FileResponse(evidence, media_type="image/jpeg", filename=evidence.name)


def _result_file(key: str, media_type: str, filename: str) -> FileResponse:
    result = _state_snapshot().get("result") or {}
    value = result.get(key)
    path = Path(value) if value else None
    if path is None or not path.is_file():
        raise HTTPException(status_code=404, detail="Run analysis first")
    return FileResponse(path, media_type=media_type, filename=filename)


def _unloading_result_file(key: str, media_type: str, filename: str) -> FileResponse:
    result = _unloading_state_snapshot().get("result") or {}
    value = result.get(key)
    path = Path(value) if value else None
    if path is None or not path.is_file():
        raise HTTPException(status_code=404, detail="Run paddy unloading analysis first")
    return FileResponse(path, media_type=media_type, filename=filename)


def _bag_counter_result_file(key: str, media_type: str, filename: str) -> FileResponse:
    result = _bag_counter_state_snapshot().get("result") or {}
    value = result.get(key)
    path = Path(value) if value else None
    if path is None or not path.is_file():
        raise HTTPException(status_code=404, detail="Run the conveyor bag counter first")
    return FileResponse(path, media_type=media_type, filename=filename)


def _loading_result_file(key: str, media_type: str, filename: str) -> FileResponse:
    result = _loading_state_snapshot().get("result") or {}
    value = result.get(key)
    path = Path(value) if value else None
    if path is None or not path.is_file():
        raise HTTPException(status_code=404, detail="Run Loading Bay analysis first")
    return FileResponse(path, media_type=media_type, filename=filename)


def _exit_result_file(key: str, media_type: str, filename: str) -> FileResponse:
    result = _exit_state_snapshot().get("result") or {}
    value = result.get(key)
    path = Path(value) if value else None
    if path is None or not path.is_file():
        raise HTTPException(status_code=404, detail="Run Exit Gate analysis first")
    return FileResponse(path, media_type=media_type, filename=filename)


@app.get("/media/output")
def output_video() -> FileResponse:
    return _result_file("output_video", "video/mp4", "gate_anpr_annotated.mp4")


@app.get("/download/summary")
def download_summary() -> FileResponse:
    return _result_file("summary_json", "application/json", "gate_anpr_summary.json")


@app.get("/download/observations")
def download_observations() -> FileResponse:
    return _result_file("observations_csv", "text/csv", "gate_anpr_observations.csv")


@app.get("/download/video")
def download_video() -> FileResponse:
    return output_video()


@app.get("/media/unloading/output")
def unloading_output_video() -> FileResponse:
    return _unloading_result_file("output_video", "video/mp4", "paddy_unloading_annotated.mp4")


@app.get("/api/unloading/evidence")
def unloading_evidence() -> FileResponse:
    return _unloading_result_file("evidence_path", "image/jpeg", "paddy_unloading_evidence.jpg")


@app.get("/download/unloading/summary")
def download_unloading_summary() -> FileResponse:
    return _unloading_result_file("summary_json", "application/json", "paddy_unloading_summary.json")


@app.get("/download/unloading/observations")
def download_unloading_observations() -> FileResponse:
    return _unloading_result_file(
        "observations_csv", "text/csv", "paddy_unloading_observations.csv"
    )


@app.get("/media/bag-counter/output")
def bag_counter_output_video() -> FileResponse:
    return _bag_counter_result_file(
        "output_video", "video/mp4", "paddy_bag_counter_annotated.mp4"
    )


@app.get("/download/bag-counter/summary")
def download_bag_counter_summary() -> FileResponse:
    return _bag_counter_result_file(
        "summary_json", "application/json", "paddy_bag_counter_summary.json"
    )


@app.get("/download/bag-counter/events")
def download_bag_counter_events() -> FileResponse:
    return _bag_counter_result_file(
        "events_csv", "text/csv", "paddy_bag_count_events.csv"
    )


@app.get("/media/loading-bay/output")
def loading_bay_output_video() -> FileResponse:
    return _loading_result_file(
        "output_video", "video/mp4", "loading_bay_annotated.mp4"
    )


@app.get("/download/loading-bay/summary")
def download_loading_bay_summary() -> FileResponse:
    return _loading_result_file(
        "summary_json", "application/json", "loading_bay_summary.json"
    )


@app.get("/download/loading-bay/events")
def download_loading_bay_events() -> FileResponse:
    return _loading_result_file(
        "events_csv", "text/csv", "loading_bay_events.csv"
    )


@app.get("/media/exit-gate/output")
def exit_gate_output_video() -> FileResponse:
    return _exit_result_file("output_video", "video/mp4", "exit_gate_annotated.mp4")


@app.get("/download/exit-gate/summary")
def download_exit_gate_summary() -> FileResponse:
    return _exit_result_file("summary_json", "application/json", "exit_gate_summary.json")


@app.get("/download/exit-gate/observations")
def download_exit_gate_observations() -> FileResponse:
    return _exit_result_file(
        "observations_csv", "text/csv", "exit_gate_observations.csv"
    )


@app.get("/download/full-workflow/summary")
def download_full_workflow_summary() -> FileResponse:
    summary = _available_full_workflow_summary()
    value = summary.get("summary_json")
    path = Path(value) if value else None
    if path is None or not path.is_file():
        raise HTTPException(status_code=404, detail="Run the combined demo workflow first")
    return FileResponse(
        path, media_type="application/json", filename="full_workflow_summary.json"
    )


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("app:app", host="127.0.0.1", port=8501, reload=False)
