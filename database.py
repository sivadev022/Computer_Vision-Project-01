"""Small SQLite helper used by the surveillance dashboard."""

from __future__ import annotations

import csv
import copy
import json
import sqlite3
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path


DEFAULT_SETTINGS = {
    "confidence_threshold": 0.45,
    "monitored_classes": ["person", "backpack", "suitcase", "bicycle", "car", "motorcycle"],
    "alert_classes": ["person", "backpack", "suitcase", "bicycle", "car", "motorcycle"],
    "camera_index": 0,
    "detection_interval": 1,
    "restricted_zone": {"enabled": False, "x": 0.35, "y": 0.25, "width": 0.3, "height": 0.45},
}


class Database:
    def __init__(self, database_path: str | Path):
        self.database_path = str(database_path)

    @contextmanager
    def connection(self):
        # A camera stream and a video worker can both write events.  WAL mode
        # and a small wait make those normal short overlaps reliable instead of
        # failing with "database is locked".
        connection = sqlite3.connect(self.database_path, timeout=10)
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA busy_timeout = 10000")
        try:
            yield connection
            connection.commit()
        finally:
            connection.close()

    def initialize(self):
        with self.connection() as connection:
            connection.execute("PRAGMA journal_mode = WAL")
            connection.executescript(
                """
                CREATE TABLE IF NOT EXISTS events (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    created_at TEXT NOT NULL,
                    event_type TEXT NOT NULL,
                    object_class TEXT,
                    confidence REAL,
                    source TEXT NOT NULL,
                    alert_message TEXT,
                    screenshot_path TEXT,
                    track_id INTEGER,
                    severity TEXT,
                    is_alert INTEGER NOT NULL DEFAULT 0,
                    acknowledged INTEGER NOT NULL DEFAULT 0
                );

                CREATE TABLE IF NOT EXISTS settings (
                    setting_key TEXT PRIMARY KEY,
                    setting_value TEXT NOT NULL
                );

                CREATE INDEX IF NOT EXISTS events_created_at_index ON events(created_at DESC);
                CREATE INDEX IF NOT EXISTS events_alert_index ON events(is_alert, acknowledged);
                """
            )
            for key, value in DEFAULT_SETTINGS.items():
                connection.execute(
                    "INSERT OR IGNORE INTO settings (setting_key, setting_value) VALUES (?, ?)",
                    (key, json.dumps(value)),
                )

    def get_settings(self):
        settings = copy.deepcopy(DEFAULT_SETTINGS)
        with self.connection() as connection:
            rows = connection.execute("SELECT setting_key, setting_value FROM settings").fetchall()
        for row in rows:
            try:
                settings[row["setting_key"]] = json.loads(row["setting_value"])
            except json.JSONDecodeError:
                continue
        return settings

    def save_settings(self, settings: dict):
        with self.connection() as connection:
            for key, value in settings.items():
                connection.execute(
                    "INSERT INTO settings (setting_key, setting_value) VALUES (?, ?) "
                    "ON CONFLICT(setting_key) DO UPDATE SET setting_value = excluded.setting_value",
                    (key, json.dumps(value)),
                )

    def add_event(
        self,
        event_type: str,
        source: str,
        object_class: str | None = None,
        confidence: float | None = None,
        alert_message: str | None = None,
        screenshot_path: str | None = None,
        track_id: int | None = None,
        severity: str | None = None,
        is_alert: bool = False,
    ):
        with self.connection() as connection:
            cursor = connection.execute(
                """
                INSERT INTO events (
                    created_at, event_type, object_class, confidence, source, alert_message,
                    screenshot_path, track_id, severity, is_alert
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    datetime.now().isoformat(timespec="seconds"),
                    event_type,
                    object_class,
                    confidence,
                    source,
                    alert_message,
                    screenshot_path,
                    track_id,
                    severity,
                    int(is_alert),
                ),
            )
            return cursor.lastrowid

    def get_events(self, event_type=None, date_value=None, alerts_only=False, limit=200):
        query = "SELECT * FROM events WHERE 1 = 1"
        parameters = []
        if event_type:
            query += " AND event_type = ?"
            parameters.append(event_type)
        if date_value:
            query += " AND DATE(created_at) = ?"
            parameters.append(date_value)
        if alerts_only:
            query += " AND is_alert = 1"
        query += " ORDER BY datetime(created_at) DESC LIMIT ?"
        parameters.append(limit)
        with self.connection() as connection:
            return [dict(row) for row in connection.execute(query, parameters).fetchall()]

    def get_event(self, event_id: int):
        with self.connection() as connection:
            row = connection.execute("SELECT * FROM events WHERE id = ?", (event_id,)).fetchone()
        return dict(row) if row else None

    def delete_event(self, event_id: int):
        with self.connection() as connection:
            return connection.execute("DELETE FROM events WHERE id = ?", (event_id,)).rowcount > 0

    def acknowledge_alert(self, event_id: int):
        with self.connection() as connection:
            return connection.execute(
                "UPDATE events SET acknowledged = 1 WHERE id = ? AND is_alert = 1", (event_id,)
            ).rowcount > 0

    def get_summary(self):
        with self.connection() as connection:
            detection_count = connection.execute(
                "SELECT COUNT(*) FROM events WHERE event_type = 'detection'"
            ).fetchone()[0]
            object_count = connection.execute(
                "SELECT COUNT(*) FROM events WHERE event_type = 'detection' AND object_class != 'person'"
            ).fetchone()[0]
            people_count = connection.execute(
                "SELECT COUNT(*) FROM events WHERE event_type = 'detection' AND object_class = 'person'"
            ).fetchone()[0]
            open_alerts = connection.execute(
                "SELECT COUNT(*) FROM events WHERE is_alert = 1 AND acknowledged = 0"
            ).fetchone()[0]
        return {
            "total_detections": detection_count,
            "people_events": people_count,
            "object_events": object_count,
            "open_alerts": open_alerts,
        }

    def export_events(self, output_path: str | Path):
        rows = self.get_events(limit=100000)
        fieldnames = [
            "id", "created_at", "event_type", "object_class", "confidence", "source",
            "alert_message", "screenshot_path", "track_id", "severity", "is_alert", "acknowledged",
        ]
        with open(output_path, "w", newline="", encoding="utf-8") as file_handle:
            writer = csv.DictWriter(file_handle, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(rows)
