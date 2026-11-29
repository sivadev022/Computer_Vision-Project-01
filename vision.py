"""YOLO inference, simple centroid tracking, and rule checks."""

from __future__ import annotations

import math
import threading
import time
from collections import defaultdict
from datetime import datetime
from pathlib import Path

import cv2

try:
    from ultralytics import YOLO
    ULTRALYTICS_IMPORT_ERROR = None
except ImportError as error:  # Lets the web application explain a missing dependency.
    YOLO = None
    ULTRALYTICS_IMPORT_ERROR = str(error)


class PersonTracker:
    """A small centroid tracker. It is deliberately simple and not re-identification."""

    def __init__(self, max_distance=90, max_missing_frames=25):
        self.max_distance = max_distance
        self.max_missing_frames = max_missing_frames
        self.next_track_id = 1
        self.tracks = {}
        self.frame_number = 0
        self.zone_track_ids = set()

    def update(self, person_boxes):
        self.frame_number += 1
        centers = [((box[0] + box[2]) / 2, (box[1] + box[3]) / 2) for box in person_boxes]
        assigned_tracks = {}
        candidates = []
        for box_index, center in enumerate(centers):
            for track_id, track in self.tracks.items():
                distance = math.dist(center, track["center"])
                if distance < self.max_distance:
                    candidates.append((distance, box_index, track_id))

        used_boxes = set()
        used_tracks = set()
        # Match the nearest pairs first. This is still a deliberately simple
        # tracker, but is less dependent on the detector's box ordering.
        for _distance, box_index, track_id in sorted(candidates):
            if box_index in used_boxes or track_id in used_tracks:
                continue
            self.tracks[track_id]["center"] = centers[box_index]
            self.tracks[track_id]["last_seen"] = self.frame_number
            assigned_tracks[box_index] = track_id
            used_boxes.add(box_index)
            used_tracks.add(track_id)

        for box_index, center in enumerate(centers):
            if box_index in assigned_tracks:
                continue
            track_id = self.next_track_id
            self.next_track_id += 1
            self.tracks[track_id] = {"center": center, "last_seen": self.frame_number}
            assigned_tracks[box_index] = track_id

        expired_track_ids = [
            track_id
            for track_id, track in self.tracks.items()
            if self.frame_number - track["last_seen"] > self.max_missing_frames
        ]
        for track_id in expired_track_ids:
            self.tracks.pop(track_id, None)
            self.zone_track_ids.discard(track_id)

        return assigned_tracks


class VisionEngine:
    def __init__(self, database, static_directory):
        self.database = database
        self.static_directory = Path(static_directory)
        self.model = None
        self.model_status = "not_loaded"
        self.model_error = None
        self.model_lock = threading.Lock()
        self.inference_lock = threading.Lock()
        self.trackers = defaultdict(PersonTracker)
        self.event_cooldowns = {}

    def get_model_state(self):
        message = {
            "not_loaded": "Model will download when a source is first analysed.",
            "loading": "Loading YOLO model. The first download can take a moment.",
            "ready": "YOLO model ready.",
            "error": self.model_error or "YOLO model is unavailable.",
        }.get(self.model_status, "Model status unavailable.")
        return {"status": self.model_status, "message": message}

    def load_model(self):
        with self.model_lock:
            if self.model is not None:
                return self.model
            if YOLO is None:
                self.model_status = "error"
                self.model_error = f"Ultralytics is not installed: {ULTRALYTICS_IMPORT_ERROR}"
                raise RuntimeError(self.model_error)

            self.model_status = "loading"
            self.model_error = None
            try:
                # Ultralytics downloads this compact COCO-pretrained model on first use.
                self.model = YOLO("yolo11n.pt")
                self.model_status = "ready"
                return self.model
            except Exception as error:
                self.model_status = "error"
                self.model_error = f"Could not load yolo11n.pt: {error}"
                raise RuntimeError(self.model_error) from error

    def reset_source(self, source):
        self.trackers.pop(source, None)
        cooldown_keys = [key for key in self.event_cooldowns if key[0] == source]
        for key in cooldown_keys:
            self.event_cooldowns.pop(key, None)

    def process_frame(self, camera_frame, source, settings, log_events=True):
        model = self.load_model()
        try:
            threshold = float(settings.get("confidence_threshold", 0.45))
        except (TypeError, ValueError) as error:
            raise RuntimeError("The saved confidence threshold is invalid.") from error
        threshold = min(max(threshold, 0.05), 0.95)
        monitored_values = settings.get("monitored_classes", [])
        if not isinstance(monitored_values, (list, tuple, set)):
            raise RuntimeError("The saved monitored classes are invalid.")
        monitored_classes = set(monitored_values)

        with self.inference_lock:
            result = model(camera_frame, conf=threshold, verbose=False)[0]

        detected_objects = []
        if result.boxes is not None:
            for box, confidence, class_index in zip(
                result.boxes.xyxy.tolist(), result.boxes.conf.tolist(), result.boxes.cls.tolist()
            ):
                object_class = result.names[int(class_index)]
                if monitored_classes and object_class not in monitored_classes:
                    continue
                detected_objects.append(
                    {
                        "class_name": object_class,
                        "confidence": round(float(confidence), 3),
                        "box": [int(value) for value in box],
                        "track_id": None,
                    }
                )

        person_positions = [index for index, item in enumerate(detected_objects) if item["class_name"] == "person"]
        person_boxes = [detected_objects[index]["box"] for index in person_positions]
        tracker = self.trackers[source]
        track_ids = tracker.update(person_boxes)
        for person_index, track_id in track_ids.items():
            detected_objects[person_positions[person_index]]["track_id"] = track_id

        annotated_frame = camera_frame.copy()
        zone = settings.get("restricted_zone", {})
        zone_bounds = self._draw_restricted_zone(annotated_frame, zone)
        new_alerts = []

        for detected_object in detected_objects:
            self._draw_detection(annotated_frame, detected_object)
            if log_events:
                alert = self._record_detection_event(detected_object, source, settings)
                if alert:
                    new_alerts.append(alert)

        if zone.get("enabled") and zone_bounds:
            for detected_object in detected_objects:
                if detected_object["class_name"] != "person" or detected_object["track_id"] is None:
                    continue
                is_inside = self._is_inside_zone(detected_object["box"], zone_bounds)
                track_id = detected_object["track_id"]
                if is_inside and track_id not in tracker.zone_track_ids:
                    tracker.zone_track_ids.add(track_id)
                    if log_events:
                        screenshot_path = self._save_alert_screenshot(annotated_frame, source, track_id)
                        message = f"Person #{track_id} entered the restricted zone on {source}."
                        self.database.add_event(
                            "restricted_zone",
                            source,
                            "person",
                            detected_object["confidence"],
                            message,
                            screenshot_path,
                            track_id,
                            "high",
                            True,
                        )
                        new_alerts.append({"severity": "high", "message": message})
                elif not is_inside:
                    tracker.zone_track_ids.discard(track_id)

        people_count = len(person_positions)
        return {
            "frame": annotated_frame,
            "detections": detected_objects,
            "people_count": people_count,
            "object_count": max(len(detected_objects) - people_count, 0),
            "alerts": new_alerts,
        }

    def _draw_detection(self, frame, detected_object):
        left, top, right, bottom = detected_object["box"]
        is_person = detected_object["class_name"] == "person"
        color = (70, 185, 255) if is_person else (92, 220, 146)
        cv2.rectangle(frame, (left, top), (right, bottom), color, 2)
        label = f"{detected_object['class_name']} {detected_object['confidence']:.0%}"
        if detected_object["track_id"] is not None:
            label = f"{label}  ID {detected_object['track_id']}"
        label_width = max(100, len(label) * 8)
        cv2.rectangle(frame, (left, max(0, top - 24)), (left + label_width, top), color, -1)
        cv2.putText(frame, label, (left + 4, top - 7), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (16, 22, 30), 1)

    def _draw_restricted_zone(self, frame, zone):
        if not zone.get("enabled"):
            return None
        height, width = frame.shape[:2]
        left = int(float(zone.get("x", 0.35)) * width)
        top = int(float(zone.get("y", 0.25)) * height)
        right = int((float(zone.get("x", 0.35)) + float(zone.get("width", 0.3))) * width)
        bottom = int((float(zone.get("y", 0.25)) + float(zone.get("height", 0.45))) * height)
        left, right = sorted((max(0, left), min(width, right)))
        top, bottom = sorted((max(0, top), min(height, bottom)))
        cv2.rectangle(frame, (left, top), (right, bottom), (78, 107, 255), 2)
        cv2.putText(frame, "RESTRICTED ZONE", (left + 5, top + 20), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (78, 107, 255), 2)
        return left, top, right, bottom

    @staticmethod
    def _is_inside_zone(box, zone_bounds):
        left, top, right, bottom = box
        center_x = (left + right) / 2
        center_y = (top + bottom) / 2
        zone_left, zone_top, zone_right, zone_bottom = zone_bounds
        return zone_left <= center_x <= zone_right and zone_top <= center_y <= zone_bottom

    def _record_detection_event(self, detected_object, source, settings):
        track_id = detected_object["track_id"]
        identity = track_id if track_id is not None else detected_object["class_name"]
        cooldown_key = (source, detected_object["class_name"], identity)
        current_time = time.monotonic()
        if current_time - self.event_cooldowns.get(cooldown_key, 0) < 12:
            return None
        self.event_cooldowns[cooldown_key] = current_time

        alert_classes = set(settings.get("alert_classes", []))
        is_alert = detected_object["class_name"] in alert_classes
        message = None
        severity = None
        if is_alert:
            identifier = f" #{track_id}" if track_id is not None else ""
            message = f"{detected_object['class_name'].title()}{identifier} detected on {source}."
            severity = "medium"
        self.database.add_event(
            "detection",
            source,
            detected_object["class_name"],
            detected_object["confidence"],
            message,
            track_id=track_id,
            severity=severity,
            is_alert=is_alert,
        )
        return {"severity": severity, "message": message} if is_alert else None

    def _save_alert_screenshot(self, frame, source, track_id):
        safe_source = "".join(character if character.isalnum() else "_" for character in source)
        filename = f"zone_{safe_source}_{track_id}_{datetime.now().strftime('%Y%m%d_%H%M%S_%f')}.jpg"
        relative_path = Path("events") / filename
        if cv2.imwrite(str(self.static_directory / relative_path), frame):
            return relative_path.as_posix()
        return None
