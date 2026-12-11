"""SQLite-backed Gate Entry and unloading workflow ledger for the local POC."""

from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sqlite3
from typing import Any


VALID_REVIEW_STATUSES = frozenset({"NEEDS_REVIEW", "CONFIRMED", "REJECTED"})


class GateEventStore:
    def __init__(self, database_path: str | Path) -> None:
        self.database_path = Path(database_path)
        self.database_path.parent.mkdir(parents=True, exist_ok=True)
        self._initialize()

    def _connect(self) -> sqlite3.Connection:
        connection = sqlite3.connect(self.database_path, timeout=15)
        connection.row_factory = sqlite3.Row
        return connection

    def _initialize(self) -> None:
        with self._connect() as connection:
            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS gate_events (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    event_key TEXT NOT NULL UNIQUE,
                    event_type TEXT NOT NULL DEFAULT 'ENTRY',
                    detected_plate TEXT NOT NULL,
                    corrected_plate TEXT,
                    review_status TEXT NOT NULL DEFAULT 'NEEDS_REVIEW',
                    event_time_utc TEXT NOT NULL,
                    video_time_seconds REAL NOT NULL,
                    confidence REAL NOT NULL,
                    detection_confidence REAL NOT NULL,
                    track_id INTEGER NOT NULL,
                    decision_method TEXT NOT NULL,
                    support_count INTEGER NOT NULL,
                    source_video TEXT NOT NULL,
                    evidence_path TEXT,
                    created_at_utc TEXT NOT NULL,
                    reviewed_at_utc TEXT
                )
                """
            )
            connection.execute(
                "CREATE INDEX IF NOT EXISTS idx_gate_events_time ON gate_events(event_time_utc DESC)"
            )
            gate_columns = {
                row[1] for row in connection.execute("PRAGMA table_info(gate_events)")
            }
            gate_migrations = {
                "matched_entry_event_id": "INTEGER",
                "matched_loading_session_id": "INTEGER",
                "operator_notes": "TEXT",
            }
            for column, data_type in gate_migrations.items():
                if column not in gate_columns:
                    connection.execute(
                        f"ALTER TABLE gate_events ADD COLUMN {column} {data_type}"
                    )
            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS unloading_sessions (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    session_key TEXT NOT NULL UNIQUE,
                    gate_event_id INTEGER,
                    unloading_mode TEXT NOT NULL,
                    status TEXT NOT NULL DEFAULT 'COMPLETED',
                    source_video TEXT NOT NULL,
                    unloading_detected INTEGER NOT NULL,
                    active_duration_seconds REAL NOT NULL,
                    active_ratio REAL NOT NULL,
                    average_workers REAL NOT NULL,
                    peak_workers INTEGER NOT NULL,
                    vehicle_seen INTEGER NOT NULL,
                    evidence_path TEXT,
                    output_video TEXT NOT NULL,
                    summary_json TEXT NOT NULL,
                    expected_bag_count INTEGER,
                    actual_bag_count INTEGER,
                    bag_weight_kg REAL,
                    count_method TEXT,
                    vision_estimated_bag_count INTEGER,
                    bag_count_confidence TEXT,
                    bag_count_method TEXT,
                    bag_counter_source_video TEXT,
                    bag_counter_output_video TEXT,
                    bag_counter_summary_json TEXT,
                    kpi_notes TEXT,
                    kpi_reviewed_at_utc TEXT,
                    created_at_utc TEXT NOT NULL,
                    FOREIGN KEY (gate_event_id) REFERENCES gate_events(id)
                )
                """
            )
            existing_columns = {
                row[1] for row in connection.execute("PRAGMA table_info(unloading_sessions)")
            }
            migrations = {
                "expected_bag_count": "INTEGER",
                "actual_bag_count": "INTEGER",
                "bag_weight_kg": "REAL",
                "count_method": "TEXT",
                "vision_estimated_bag_count": "INTEGER",
                "bag_count_confidence": "TEXT",
                "bag_count_method": "TEXT",
                "bag_counter_source_video": "TEXT",
                "bag_counter_output_video": "TEXT",
                "bag_counter_summary_json": "TEXT",
                "kpi_notes": "TEXT",
                "kpi_reviewed_at_utc": "TEXT",
            }
            for column, data_type in migrations.items():
                if column not in existing_columns:
                    connection.execute(
                        f"ALTER TABLE unloading_sessions ADD COLUMN {column} {data_type}"
                    )
            connection.execute(
                "CREATE INDEX IF NOT EXISTS idx_unloading_gate_event ON unloading_sessions(gate_event_id)"
            )
            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS loading_sessions (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    session_key TEXT NOT NULL UNIQUE,
                    vehicle_plate TEXT NOT NULL,
                    dispatch_order TEXT NOT NULL,
                    customer_name TEXT,
                    product_name TEXT NOT NULL,
                    expected_package_count INTEGER,
                    vision_count INTEGER NOT NULL,
                    verified_count INTEGER,
                    package_weight_kg REAL,
                    count_method TEXT NOT NULL,
                    count_confidence TEXT NOT NULL,
                    loading_duration_seconds REAL NOT NULL,
                    source_video TEXT NOT NULL,
                    output_video TEXT NOT NULL,
                    summary_json TEXT NOT NULL,
                    events_csv TEXT NOT NULL,
                    review_status TEXT NOT NULL DEFAULT 'NEEDS_REVIEW',
                    created_at_utc TEXT NOT NULL,
                    reviewed_at_utc TEXT,
                    operator_notes TEXT
                )
                """
            )
            connection.execute(
                "CREATE INDEX IF NOT EXISTS idx_loading_time ON loading_sessions(created_at_utc DESC)"
            )
            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS demo_workflow_runs (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    run_key TEXT NOT NULL UNIQUE,
                    source_video TEXT NOT NULL,
                    status TEXT NOT NULL,
                    stage_ranges_json TEXT NOT NULL,
                    summary_json TEXT NOT NULL,
                    result_json TEXT NOT NULL,
                    created_at_utc TEXT NOT NULL,
                    completed_at_utc TEXT NOT NULL
                )
                """
            )
            connection.execute(
                "CREATE INDEX IF NOT EXISTS idx_demo_workflow_time ON demo_workflow_runs(completed_at_utc DESC)"
            )

    @staticmethod
    def _event_key(
        source_video: str,
        track_id: int,
        first_seen_seconds: float,
        event_type: str = "ENTRY",
    ) -> str:
        prefix = "" if event_type == "ENTRY" else f"{event_type}|"
        identity = f"{prefix}{Path(source_video).resolve()}|{track_id}|{first_seen_seconds:.3f}"
        return hashlib.sha256(identity.encode("utf-8")).hexdigest()

    def record_analysis(
        self, summary: dict[str, Any], event_type: str = "ENTRY"
    ) -> list[int]:
        """Record accepted track decisions and return their event IDs.

        Reprocessing the same source/track/time is idempotent and returns the
        existing event rather than creating duplicate gate entries.
        """

        normalized_type = event_type.strip().upper()
        if normalized_type not in {"ENTRY", "EXIT"}:
            raise ValueError(f"Unsupported gate event type: {normalized_type}")
        source_video = summary["input_video"]
        event_time = summary.get("created_at_utc") or datetime.now(timezone.utc).isoformat()
        created_at = datetime.now(timezone.utc).isoformat()
        event_ids: list[int] = []
        with self._connect() as connection:
            for vehicle in summary.get("vehicles", []):
                if not vehicle.get("accepted"):
                    continue
                event_key = self._event_key(
                    source_video,
                    int(vehicle["track_id"]),
                    float(vehicle["first_seen_seconds"]),
                    normalized_type,
                )
                connection.execute(
                    """
                    INSERT OR IGNORE INTO gate_events (
                        event_key, event_type, detected_plate, review_status,
                        event_time_utc, video_time_seconds, confidence,
                        detection_confidence, track_id, decision_method,
                        support_count, source_video, evidence_path, created_at_utc
                    ) VALUES (?, ?, ?, 'NEEDS_REVIEW', ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        event_key,
                        normalized_type,
                        vehicle["final_plate"],
                        event_time,
                        float(vehicle["first_seen_seconds"]),
                        float(vehicle["mean_ocr_confidence"]),
                        float(vehicle["best_detection_confidence"]),
                        int(vehicle["track_id"]),
                        vehicle.get("decision_method", "unknown"),
                        int(vehicle.get("vote_count", 0)),
                        source_video,
                        vehicle.get("best_crop_path"),
                        created_at,
                    ),
                )
                row = connection.execute(
                    "SELECT id FROM gate_events WHERE event_key = ?", (event_key,)
                ).fetchone()
                if row:
                    event_ids.append(int(row["id"]))
        if normalized_type == "EXIT":
            for event_id in event_ids:
                event = self.get_event(event_id)
                if event is not None:
                    self._auto_match_exit(event_id, event["display_plate"])
        return event_ids

    def list_events(
        self, limit: int = 100, event_type: str | None = None
    ) -> list[dict[str, Any]]:
        safe_limit = min(max(int(limit), 1), 500)
        with self._connect() as connection:
            if event_type is None:
                rows = connection.execute(
                    "SELECT * FROM gate_events ORDER BY id DESC LIMIT ?", (safe_limit,)
                ).fetchall()
            else:
                rows = connection.execute(
                    "SELECT * FROM gate_events WHERE event_type = ? ORDER BY id DESC LIMIT ?",
                    (event_type.strip().upper(), safe_limit),
                ).fetchall()
        events: list[dict[str, Any]] = []
        for row in rows:
            event = dict(row)
            event["display_plate"] = event["corrected_plate"] or event["detected_plate"]
            events.append(event)
        return events

    @staticmethod
    def _seconds_between(start: str | None, end: str | None) -> float | None:
        if not start or not end:
            return None
        try:
            seconds = (datetime.fromisoformat(end) - datetime.fromisoformat(start)).total_seconds()
        except ValueError:
            return None
        return round(seconds, 3) if seconds >= 0 else None

    def _auto_match_exit(self, event_id: int, plate: str) -> None:
        normalized = plate.strip().upper()
        with self._connect() as connection:
            entry = connection.execute(
                """
                SELECT id FROM gate_events
                WHERE event_type = 'ENTRY' AND review_status != 'REJECTED'
                  AND UPPER(COALESCE(corrected_plate, detected_plate)) = ?
                ORDER BY event_time_utc DESC, id DESC LIMIT 1
                """,
                (normalized,),
            ).fetchone()
            loading = connection.execute(
                """
                SELECT id FROM loading_sessions WHERE UPPER(vehicle_plate) = ?
                ORDER BY created_at_utc DESC, id DESC LIMIT 1
                """,
                (normalized,),
            ).fetchone()
            connection.execute(
                """
                UPDATE gate_events
                SET matched_entry_event_id = ?, matched_loading_session_id = ?
                WHERE id = ? AND event_type = 'EXIT'
                """,
                (
                    int(entry["id"]) if entry else None,
                    int(loading["id"]) if loading else None,
                    int(event_id),
                ),
            )

    def list_exit_events(self, limit: int = 100) -> list[dict[str, Any]]:
        events = self.list_events(limit, "EXIT")
        for event in events:
            entry = (
                self.get_event(event["matched_entry_event_id"])
                if event.get("matched_entry_event_id")
                else None
            )
            loading = (
                self.get_loading_session(event["matched_loading_session_id"])
                if event.get("matched_loading_session_id")
                else None
            )
            event["matched_entry"] = entry
            event["matched_loading"] = loading
            event["dwell_seconds"] = self._seconds_between(
                entry.get("event_time_utc") if entry else None,
                event.get("event_time_utc"),
            )
            has_match = entry is not None or loading is not None
            if event["review_status"] == "REJECTED":
                event["match_status"] = "REJECTED"
            elif event["review_status"] == "CONFIRMED":
                event["match_status"] = "MATCHED" if has_match else "UNMATCHED"
            else:
                event["match_status"] = "CANDIDATE_MATCH" if has_match else "REVIEW_REQUIRED"
        return events

    def review_exit_event(
        self,
        event_id: int,
        review_status: str,
        corrected_plate: str | None = None,
        notes: str | None = None,
    ) -> dict[str, Any] | None:
        current = self.get_event(event_id)
        if current is None or current["event_type"] != "EXIT":
            return None
        reviewed = self.review_event(event_id, review_status, corrected_plate)
        if reviewed is None:
            return None
        with self._connect() as connection:
            connection.execute(
                "UPDATE gate_events SET operator_notes = ? WHERE id = ?",
                (notes.strip() if notes else None, int(event_id)),
            )
        if reviewed["review_status"] == "CONFIRMED":
            self._auto_match_exit(event_id, reviewed["display_plate"])
        elif reviewed["review_status"] == "REJECTED":
            with self._connect() as connection:
                connection.execute(
                    """
                    UPDATE gate_events SET matched_entry_event_id = NULL,
                        matched_loading_session_id = NULL WHERE id = ?
                    """,
                    (int(event_id),),
                )
        return next(
            (event for event in self.list_exit_events(500) if event["id"] == int(event_id)),
            None,
        )

    def get_event(self, event_id: int) -> dict[str, Any] | None:
        with self._connect() as connection:
            row = connection.execute(
                "SELECT * FROM gate_events WHERE id = ?", (int(event_id),)
            ).fetchone()
        if row is None:
            return None
        event = dict(row)
        event["display_plate"] = event["corrected_plate"] or event["detected_plate"]
        return event

    def review_event(
        self,
        event_id: int,
        review_status: str,
        corrected_plate: str | None = None,
    ) -> dict[str, Any] | None:
        status = review_status.strip().upper()
        if status not in VALID_REVIEW_STATUSES:
            raise ValueError(f"Unsupported review status: {status}")
        corrected = corrected_plate.strip().upper() if corrected_plate else None
        reviewed_at = (
            datetime.now(timezone.utc).isoformat()
            if status in {"CONFIRMED", "REJECTED"}
            else None
        )
        with self._connect() as connection:
            cursor = connection.execute(
                """
                UPDATE gate_events
                SET review_status = ?, corrected_plate = ?, reviewed_at_utc = ?
                WHERE id = ?
                """,
                (status, corrected, reviewed_at, int(event_id)),
            )
            if cursor.rowcount == 0:
                return None
        return self.get_event(event_id)

    @staticmethod
    def _unloading_key(source_video: str, gate_event_id: int | None) -> str:
        identity = f"{Path(source_video).resolve()}|gate_event={gate_event_id or 'unlinked'}"
        return hashlib.sha256(identity.encode("utf-8")).hexdigest()

    def record_unloading_analysis(
        self,
        summary: dict[str, Any],
        gate_event_id: int | None,
    ) -> int:
        """Attach an unloading result to a gate entry and return the session ID."""

        if gate_event_id is not None and self.get_event(gate_event_id) is None:
            raise ValueError(f"Gate event not found: {gate_event_id}")
        source_video = summary["input_video"]
        session_key = self._unloading_key(source_video, gate_event_id)
        activity = summary["activity"]
        workforce = summary["workforce"]
        bag_count = summary.get("bag_count") or {}
        values = (
            gate_event_id,
            summary.get("unloading_mode", "UNSPECIFIED"),
            source_video,
            int(bool(activity["unloading_detected"])),
            float(activity["active_duration_seconds"]),
            float(activity["active_ratio"]),
            float(workforce["average_workers"]),
            int(workforce["peak_workers"]),
            int(bool(summary.get("vehicle_seen"))),
            summary.get("evidence_path"),
            summary["output_video"],
            summary["summary_json"],
            summary.get("created_at_utc") or datetime.now(timezone.utc).isoformat(),
        )
        with self._connect() as connection:
            connection.execute(
                """
                INSERT INTO unloading_sessions (
                    session_key, gate_event_id, unloading_mode, status, source_video,
                    unloading_detected, active_duration_seconds, active_ratio,
                    average_workers, peak_workers, vehicle_seen, evidence_path,
                    output_video, summary_json, created_at_utc
                ) VALUES (?, ?, ?, 'COMPLETED', ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(session_key) DO UPDATE SET
                    unloading_mode = excluded.unloading_mode,
                    unloading_detected = excluded.unloading_detected,
                    active_duration_seconds = excluded.active_duration_seconds,
                    active_ratio = excluded.active_ratio,
                    average_workers = excluded.average_workers,
                    peak_workers = excluded.peak_workers,
                    vehicle_seen = excluded.vehicle_seen,
                    evidence_path = excluded.evidence_path,
                    output_video = excluded.output_video,
                    summary_json = excluded.summary_json,
                    created_at_utc = excluded.created_at_utc
                """,
                (session_key, *values),
            )
            row = connection.execute(
                "SELECT id FROM unloading_sessions WHERE session_key = ?", (session_key,)
            ).fetchone()
            connection.execute(
                """
                UPDATE unloading_sessions
                SET vision_estimated_bag_count = ?, bag_count_confidence = ?,
                    bag_count_method = ?
                WHERE session_key = ?
                """,
                (
                    bag_count.get("vision_estimated_count"),
                    bag_count.get("confidence_label"),
                    bag_count.get("method"),
                    session_key,
                ),
            )
        if row is None:
            raise RuntimeError("Unloading session was not saved")
        return int(row["id"])

    def list_unloading_sessions(self, limit: int = 100) -> list[dict[str, Any]]:
        safe_limit = min(max(int(limit), 1), 500)
        with self._connect() as connection:
            rows = connection.execute(
                """
                SELECT u.*, g.detected_plate, g.corrected_plate, g.review_status AS gate_review_status
                FROM unloading_sessions AS u
                LEFT JOIN gate_events AS g ON g.id = u.gate_event_id
                ORDER BY u.id DESC LIMIT ?
                """,
                (safe_limit,),
            ).fetchall()
        sessions = [dict(row) for row in rows]
        for session in sessions:
            session["display_plate"] = (
                session.get("corrected_plate") or session.get("detected_plate") or "UNLINKED"
            )
            session["unloading_detected"] = bool(session["unloading_detected"])
            session["vehicle_seen"] = bool(session["vehicle_seen"])
            bag_count = session.get("actual_bag_count")
            duration = float(session["active_duration_seconds"])
            session["bags_per_minute"] = (
                round(float(bag_count) * 60.0 / duration, 3)
                if bag_count is not None and duration > 0
                else None
            )
            session["seconds_per_bag"] = (
                round(duration / float(bag_count), 3)
                if bag_count is not None and bag_count > 0
                else None
            )
            bag_weight = session.get("bag_weight_kg")
            session["total_paddy_weight_kg"] = (
                round(float(bag_count) * float(bag_weight), 3)
                if bag_count is not None and bag_weight is not None
                else None
            )
            expected_count = session.get("expected_bag_count")
            session["bag_variance"] = (
                int(bag_count) - int(expected_count)
                if bag_count is not None and expected_count is not None
                else None
            )
            session["bag_completion_percent"] = (
                round(float(bag_count) * 100.0 / float(expected_count), 3)
                if bag_count is not None and expected_count not in {None, 0}
                else None
            )
            worker_hours = float(session["average_workers"]) * duration / 3600.0
            session["bags_per_worker_hour"] = (
                round(float(bag_count) / worker_hours, 3)
                if bag_count is not None and worker_hours > 0
                else None
            )
        return sessions

    def get_unloading_session(self, session_id: int) -> dict[str, Any] | None:
        sessions = self.list_unloading_sessions(500)
        return next((item for item in sessions if item["id"] == int(session_id)), None)

    def update_unloading_kpis(
        self,
        session_id: int,
        actual_bag_count: int,
        expected_bag_count: int | None = None,
        bag_weight_kg: float | None = None,
        notes: str | None = None,
    ) -> dict[str, Any] | None:
        """Save an operator-verified bag tally and derived KPI inputs."""

        actual = int(actual_bag_count)
        expected = int(expected_bag_count) if expected_bag_count is not None else None
        weight = float(bag_weight_kg) if bag_weight_kg is not None else None
        if actual < 0 or (expected is not None and expected < 0):
            raise ValueError("Bag counts cannot be negative")
        if weight is not None and weight <= 0:
            raise ValueError("Bag weight must be greater than zero")
        reviewed_at = datetime.now(timezone.utc).isoformat()
        with self._connect() as connection:
            cursor = connection.execute(
                """
                UPDATE unloading_sessions
                SET actual_bag_count = ?, expected_bag_count = ?, bag_weight_kg = ?,
                    count_method = 'OPERATOR_VERIFIED', kpi_notes = ?,
                    kpi_reviewed_at_utc = ?
                WHERE id = ?
                """,
                (actual, expected, weight, notes, reviewed_at, int(session_id)),
            )
            if cursor.rowcount == 0:
                return None
        return self.get_unloading_session(session_id)

    def attach_bag_counter_result(
        self, session_id: int, summary: dict[str, Any]
    ) -> dict[str, Any] | None:
        """Attach a dedicated conveyor count to an unloading session."""

        with self._connect() as connection:
            cursor = connection.execute(
                """
                UPDATE unloading_sessions
                SET vision_estimated_bag_count = ?, bag_count_confidence = ?,
                    bag_count_method = ?, bag_counter_source_video = ?,
                    bag_counter_output_video = ?, bag_counter_summary_json = ?
                WHERE id = ?
                """,
                (
                    int(summary["counted_bags"]),
                    summary.get("confidence_label", "MEDIUM"),
                    summary.get("method", "unknown"),
                    summary["input_video"],
                    summary["output_video"],
                    summary["summary_json"],
                    int(session_id),
                ),
            )
            if cursor.rowcount == 0:
                return None
        return self.get_unloading_session(session_id)

    @staticmethod
    def _loading_key(source_video: str, vehicle_plate: str, dispatch_order: str) -> str:
        identity = (
            f"{Path(source_video).resolve()}|{vehicle_plate.strip().upper()}|"
            f"{dispatch_order.strip().upper()}"
        )
        return hashlib.sha256(identity.encode("utf-8")).hexdigest()

    def record_loading_session(
        self,
        summary: dict[str, Any],
        vehicle_plate: str,
        dispatch_order: str,
        product_name: str,
        customer_name: str | None = None,
        expected_package_count: int | None = None,
        package_weight_kg: float | None = None,
    ) -> int:
        """Store an idempotent outbound loading analysis and return its ID."""

        plate = vehicle_plate.strip().upper()
        order = dispatch_order.strip().upper()
        product = product_name.strip()
        expected = int(expected_package_count) if expected_package_count is not None else None
        weight = float(package_weight_kg) if package_weight_kg is not None else None
        if not plate or not order or not product:
            raise ValueError("Vehicle plate, dispatch order and product are required")
        if expected is not None and expected < 0:
            raise ValueError("Expected package count cannot be negative")
        if weight is not None and weight <= 0:
            raise ValueError("Package weight must be greater than zero")
        source_video = summary["input_video"]
        session_key = self._loading_key(source_video, plate, order)
        counting = summary.get("counting") or {}
        duration = float(
            counting.get("event_window_seconds") or summary["video"]["duration_seconds"]
        )
        values = (
            plate,
            order,
            customer_name.strip() if customer_name else None,
            product,
            expected,
            int(summary["counted_bags"]),
            weight,
            summary.get("method", "unknown"),
            summary.get("confidence_label", "MEDIUM"),
            duration,
            source_video,
            summary["output_video"],
            summary["summary_json"],
            summary["events_csv"],
            summary.get("created_at_utc") or datetime.now(timezone.utc).isoformat(),
        )
        with self._connect() as connection:
            connection.execute(
                """
                INSERT INTO loading_sessions (
                    session_key, vehicle_plate, dispatch_order, customer_name,
                    product_name, expected_package_count, vision_count,
                    package_weight_kg, count_method, count_confidence,
                    loading_duration_seconds, source_video, output_video,
                    summary_json, events_csv, review_status, created_at_utc
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'NEEDS_REVIEW', ?)
                ON CONFLICT(session_key) DO UPDATE SET
                    customer_name = excluded.customer_name,
                    product_name = excluded.product_name,
                    expected_package_count = excluded.expected_package_count,
                    vision_count = excluded.vision_count,
                    package_weight_kg = excluded.package_weight_kg,
                    count_method = excluded.count_method,
                    count_confidence = excluded.count_confidence,
                    loading_duration_seconds = excluded.loading_duration_seconds,
                    output_video = excluded.output_video,
                    summary_json = excluded.summary_json,
                    events_csv = excluded.events_csv,
                    created_at_utc = excluded.created_at_utc
                """,
                (session_key, *values),
            )
            row = connection.execute(
                "SELECT id FROM loading_sessions WHERE session_key = ?", (session_key,)
            ).fetchone()
        if row is None:
            raise RuntimeError("Loading session was not saved")
        return int(row["id"])

    @staticmethod
    def _loading_metrics(row: sqlite3.Row | dict[str, Any]) -> dict[str, Any]:
        session = dict(row)
        final_count = (
            session["verified_count"]
            if session["verified_count"] is not None
            else session["vision_count"]
        )
        duration = float(session["loading_duration_seconds"])
        expected = session["expected_package_count"]
        weight = session["package_weight_kg"]
        session["display_count"] = final_count
        session["count_is_verified"] = session["verified_count"] is not None
        session["packages_per_minute"] = (
            round(final_count * 60.0 / duration, 3) if duration > 0 else None
        )
        session["seconds_per_package"] = (
            round(duration / final_count, 3) if final_count > 0 else None
        )
        session["count_variance"] = (
            final_count - int(expected) if expected is not None else None
        )
        session["total_loaded_weight_kg"] = (
            round(final_count * float(weight), 3) if weight is not None else None
        )
        return session

    def list_loading_sessions(self, limit: int = 100) -> list[dict[str, Any]]:
        safe_limit = min(max(int(limit), 1), 500)
        with self._connect() as connection:
            rows = connection.execute(
                "SELECT * FROM loading_sessions ORDER BY id DESC LIMIT ?", (safe_limit,)
            ).fetchall()
        return [self._loading_metrics(row) for row in rows]

    def get_loading_session(self, session_id: int) -> dict[str, Any] | None:
        with self._connect() as connection:
            row = connection.execute(
                "SELECT * FROM loading_sessions WHERE id = ?", (int(session_id),)
            ).fetchone()
        return self._loading_metrics(row) if row is not None else None

    def verify_loading_session(
        self,
        session_id: int,
        verified_count: int,
        notes: str | None = None,
    ) -> dict[str, Any] | None:
        count = int(verified_count)
        if count < 0:
            raise ValueError("Verified package count cannot be negative")
        with self._connect() as connection:
            cursor = connection.execute(
                """
                UPDATE loading_sessions
                SET verified_count = ?, review_status = 'VERIFIED',
                    reviewed_at_utc = ?, operator_notes = ?
                WHERE id = ?
                """,
                (
                    count,
                    datetime.now(timezone.utc).isoformat(),
                    notes.strip() if notes else None,
                    int(session_id),
                ),
            )
            if cursor.rowcount == 0:
                return None
        return self.get_loading_session(session_id)

    def record_demo_workflow(self, summary: dict[str, Any]) -> int:
        source = str(summary["input_video"])
        ranges = {
            name: {
                "start_seconds": stage["start_seconds"],
                "end_seconds": stage["end_seconds"],
            }
            for name, stage in summary["stages"].items()
        }
        ranges_json = json.dumps(ranges, sort_keys=True)
        run_key = hashlib.sha256(
            f"{Path(source).resolve()}|{ranges_json}".encode("utf-8")
        ).hexdigest()
        completed_at = summary.get("created_at_utc") or datetime.now(timezone.utc).isoformat()
        result_json = json.dumps(summary, sort_keys=True)
        with self._connect() as connection:
            connection.execute(
                """
                INSERT INTO demo_workflow_runs (
                    run_key, source_video, status, stage_ranges_json,
                    summary_json, result_json, created_at_utc, completed_at_utc
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(run_key) DO UPDATE SET
                    status = excluded.status,
                    summary_json = excluded.summary_json,
                    result_json = excluded.result_json,
                    completed_at_utc = excluded.completed_at_utc
                """,
                (
                    run_key,
                    source,
                    summary["status"],
                    ranges_json,
                    summary["summary_json"],
                    result_json,
                    completed_at,
                    completed_at,
                ),
            )
            row = connection.execute(
                "SELECT id FROM demo_workflow_runs WHERE run_key = ?", (run_key,)
            ).fetchone()
        if row is None:
            raise RuntimeError("Demo workflow run was not saved")
        return int(row["id"])

    def list_demo_workflows(self, limit: int = 20) -> list[dict[str, Any]]:
        safe_limit = min(max(int(limit), 1), 100)
        with self._connect() as connection:
            rows = connection.execute(
                "SELECT * FROM demo_workflow_runs ORDER BY id DESC LIMIT ?", (safe_limit,)
            ).fetchall()
        runs: list[dict[str, Any]] = []
        for row in rows:
            run = dict(row)
            run["stage_ranges"] = json.loads(run.pop("stage_ranges_json"))
            run["result"] = json.loads(run.pop("result_json"))
            runs.append(run)
        return runs
