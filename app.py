"""Flask entry point for the smart surveillance project."""

from __future__ import annotations

import csv
import io
import os
import threading
import time
import uuid
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
from flask import Flask, Response, jsonify, render_template, request, send_file, url_for
from werkzeug.utils import secure_filename

from database import Database
from vision import VisionEngine


PROJECT_DIRECTORY = Path(__file__).resolve().parent
UPLOAD_DIRECTORY = PROJECT_DIRECTORY / "uploads"
STATIC_DIRECTORY = PROJECT_DIRECTORY / "static"
VIDEO_EXTENSIONS = {"mp4", "avi", "mov", "mkv", "webm"}
IMAGE_EXTENSIONS = {"jpg", "jpeg", "png", "bmp", "webp"}
AVAILABLE_CLASSES = ["person", "backpack", "suitcase", "bicycle", "car", "motorcycle", "bus", "truck", "dog", "cat"]


def create_app(test_config=None):
    app = Flask(__name__)
    app.config.from_mapping(
        SECRET_KEY=os.environ.get("SURVEILLANCE_SECRET", "local-development-key"),
        DATABASE=str(PROJECT_DIRECTORY / "surveillance.db"),
        MAX_CONTENT_LENGTH=250 * 1024 * 1024,
    )
    if test_config:
        app.config.update(test_config)

    UPLOAD_DIRECTORY.mkdir(exist_ok=True)
    (STATIC_DIRECTORY / "events").mkdir(exist_ok=True)
    (STATIC_DIRECTORY / "processed").mkdir(exist_ok=True)
    (STATIC_DIRECTORY / "previews").mkdir(exist_ok=True)

    database = Database(app.config["DATABASE"])
    database.initialize()
    vision_engine = VisionEngine(database, STATIC_DIRECTORY)
    camera_state = {
        "active": False,
        "status": "offline",
        "message": "Camera is not running.",
        "camera_index": None,
        "fps": 0,
        "people_count": 0,
        "object_count": 0,
        "last_frame_at": None,
    }
    camera_lock = threading.Lock()
    camera_worker_lock = threading.Lock()
    camera_capture_lock = threading.Lock()
    camera_frame_condition = threading.Condition()
    camera_stop_event = threading.Event()
    camera_thread = None
    camera_capture = None
    latest_camera_frame = {"data": None, "sequence": 0}
    analysis_jobs = {}
    jobs_lock = threading.Lock()

    def get_camera_state():
        with camera_lock:
            return camera_state.copy()

    def update_camera_state(**values):
        with camera_lock:
            camera_state.update(values)

    def allowed_file(filename, allowed_extensions):
        return "." in filename and filename.rsplit(".", 1)[1].lower() in allowed_extensions

    def save_upload(file_storage, prefix):
        extension = file_storage.filename.rsplit(".", 1)[1].lower()
        cleaned_name = secure_filename(file_storage.filename) or f"uploaded.{extension}"
        filename = f"{prefix}_{uuid.uuid4().hex[:12]}.{extension}"
        path = UPLOAD_DIRECTORY / filename
        file_storage.save(path)
        return path, cleaned_name

    def delete_event_screenshot(screenshot_path):
        if not screenshot_path:
            return
        event_directory = (STATIC_DIRECTORY / "events").resolve()
        screenshot_file = (STATIC_DIRECTORY / screenshot_path).resolve()
        try:
            screenshot_file.relative_to(event_directory)
        except ValueError:
            return
        screenshot_file.unlink(missing_ok=True)

    def get_job(job_id):
        with jobs_lock:
            job = analysis_jobs.get(job_id)
            return job.copy() if job else None

    def update_job(job_id, **values):
        with jobs_lock:
            if job_id in analysis_jobs:
                analysis_jobs[job_id].update(values)

    def make_error_frame(message):
        frame = np.zeros((360, 640, 3), dtype=np.uint8)
        cv2.putText(frame, message[:76], (22, 180), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (85, 130, 255), 1)
        success, encoded = cv2.imencode(".jpg", frame)
        return encoded.tobytes() if success else b""

    def publish_camera_frame(frame):
        encoded_success, encoded_frame = cv2.imencode(".jpg", frame)
        if not encoded_success:
            return
        with camera_frame_condition:
            latest_camera_frame["data"] = encoded_frame.tobytes()
            latest_camera_frame["sequence"] += 1
            camera_frame_condition.notify_all()

    def notify_camera_streams():
        with camera_frame_condition:
            camera_frame_condition.notify_all()

    def run_camera_worker(camera_index):
        """Own one local camera and share its annotated JPEG frames with streams."""
        nonlocal camera_capture, camera_thread
        source = f"Camera {camera_index}"
        try:
            capture = cv2.VideoCapture(camera_index)
        except Exception as error:
            update_camera_state(active=False, status="error", message=f"Camera {camera_index} could not be opened: {error}")
            notify_camera_streams()
            with camera_worker_lock:
                camera_thread = None
            return
        with camera_capture_lock:
            camera_capture = capture
        if not capture.isOpened():
            update_camera_state(active=False, status="error", message=f"Camera {camera_index} could not be opened.")
            capture.release()
            with camera_capture_lock:
                if camera_capture is capture:
                    camera_capture = None
            notify_camera_streams()
            with camera_worker_lock:
                camera_thread = None
            return

        if camera_stop_event.is_set():
            capture.release()
            with camera_capture_lock:
                camera_capture = None
            notify_camera_streams()
            with camera_worker_lock:
                camera_thread = None
            return

        update_camera_state(active=True, status="active", message=f"Camera {camera_index} is monitoring.")
        vision_engine.reset_source(source)
        last_time = time.perf_counter()
        frame_number = 0
        try:
            while not camera_stop_event.is_set():
                success, camera_frame = capture.read()
                if not success:
                    if camera_stop_event.is_set():
                        break
                    update_camera_state(active=False, status="error", message="Camera stopped returning frames.")
                    break
                frame_number += 1
                settings = database.get_settings()
                interval = max(1, int(settings.get("detection_interval", 1)))
                try:
                    if frame_number % interval == 0:
                        result = vision_engine.process_frame(camera_frame, source, settings)
                        output_frame = result["frame"]
                        people_count = result["people_count"]
                        object_count = result["object_count"]
                    else:
                        output_frame = camera_frame
                        state = get_camera_state()
                        people_count = state["people_count"]
                        object_count = state["object_count"]
                except RuntimeError as error:
                    update_camera_state(active=False, status="error", message=str(error))
                    output_frame = camera_frame.copy()
                    cv2.putText(output_frame, "YOLO model unavailable - see system status", (18, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 0, 255), 2)
                    people_count = object_count = 0
                    publish_camera_frame(output_frame)
                    break

                now = time.perf_counter()
                fps = 1 / max(now - last_time, 0.001)
                last_time = now
                update_camera_state(
                    fps=round(fps, 1),
                    people_count=people_count,
                    object_count=object_count,
                    last_frame_at=datetime.now().isoformat(timespec="seconds"),
                )
                publish_camera_frame(output_frame)
        except Exception as error:
            update_camera_state(active=False, status="error", message=f"Camera processing stopped: {error}", fps=0)
        finally:
            capture.release()
            with camera_capture_lock:
                if camera_capture is capture:
                    camera_capture = None
            if get_camera_state()["status"] != "error":
                update_camera_state(
                    active=False,
                    status="offline",
                    message="Camera is not running.",
                    fps=0,
                    people_count=0,
                    object_count=0,
                )
            camera_stop_event.set()
            notify_camera_streams()
            with camera_worker_lock:
                camera_thread = None

    def start_camera_worker(camera_index):
        nonlocal camera_thread
        with camera_worker_lock:
            if camera_thread and camera_thread.is_alive():
                return False
            camera_stop_event.clear()
            with camera_frame_condition:
                latest_camera_frame["data"] = None
                latest_camera_frame["sequence"] += 1
            update_camera_state(
                active=False,
                status="starting",
                message=f"Starting camera {camera_index}.",
                camera_index=camera_index,
                fps=0,
                people_count=0,
                object_count=0,
                last_frame_at=None,
            )
            camera_thread = threading.Thread(target=run_camera_worker, args=(camera_index,), daemon=True)
            camera_thread.start()
        return True

    def stop_camera_worker():
        with camera_worker_lock:
            worker = camera_thread
            camera_stop_event.set()
        with camera_capture_lock:
            capture = camera_capture
        if capture is not None:
            capture.release()
        notify_camera_streams()
        if worker and worker.is_alive():
            worker.join(timeout=2)
        camera_index = get_camera_state().get("camera_index")
        if camera_index is not None:
            vision_engine.reset_source(f"Camera {camera_index}")
        update_camera_state(
            active=False,
            status="offline",
            message="Camera stopped by user.",
            fps=0,
            people_count=0,
            object_count=0,
        )

    def camera_frames():
        last_sequence = -1
        while True:
            with camera_frame_condition:
                camera_frame_condition.wait_for(
                    lambda: latest_camera_frame["sequence"] != last_sequence or camera_stop_event.is_set(),
                    timeout=5,
                )
                frame_data = latest_camera_frame["data"]
                sequence = latest_camera_frame["sequence"]

            if frame_data is not None and sequence != last_sequence:
                last_sequence = sequence
                yield b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + frame_data + b"\r\n"
                continue

            state = get_camera_state()
            if state["status"] == "error":
                error_frame = make_error_frame(state["message"])
                yield b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + error_frame + b"\r\n"
                return
            if state["status"] not in {"starting", "active"}:
                return

    def analyse_video(job_id):
        job = get_job(job_id)
        if not job:
            return
        update_job(job_id, status="processing", message="Opening video and loading YOLO model.")
        capture = cv2.VideoCapture(job["input_path"])
        if not capture.isOpened():
            update_job(job_id, status="error", message="The uploaded video could not be read.")
            return

        frame_total = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        source_fps = capture.get(cv2.CAP_PROP_FPS)
        fps = source_fps if np.isfinite(source_fps) and source_fps > 0 else 25
        width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
        if width <= 0 or height <= 0:
            capture.release()
            update_job(job_id, status="error", message="The uploaded video has no readable frame dimensions.")
            return
        output_filename = f"processed_{job_id}.mp4"
        output_path = STATIC_DIRECTORY / "processed" / output_filename
        writer = cv2.VideoWriter(str(output_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))
        if not writer.isOpened():
            capture.release()
            update_job(job_id, status="error", message="Could not create the processed MP4 file.")
            return

        settings = database.get_settings()
        interval = max(1, int(settings.get("detection_interval", 1)))
        source = f"Video {job['original_name']}"
        vision_engine.reset_source(source)
        frame_number = 0
        error_message = None
        try:
            while True:
                success, camera_frame = capture.read()
                if not success:
                    break
                frame_number += 1
                if frame_number % interval == 0:
                    result = vision_engine.process_frame(camera_frame, source, settings)
                    output_frame = result["frame"]
                    update_job(
                        job_id,
                        people_count=result["people_count"],
                        object_count=result["object_count"],
                    )
                else:
                    output_frame = camera_frame
                writer.write(output_frame)
                if frame_number % 12 == 0:
                    preview_filename = f"{job_id}.jpg"
                    cv2.imwrite(str(STATIC_DIRECTORY / "previews" / preview_filename), output_frame)
                    update_job(
                        job_id,
                        progress=round((frame_number / max(frame_total, 1)) * 100, 1),
                        preview_url=f"/static/previews/{preview_filename}",
                        message=f"Analysing frame {frame_number} of {frame_total or '?'}.",
                    )
        except RuntimeError as error:
            error_message = str(error)
        except Exception as error:
            error_message = f"Video analysis stopped: {error}"
        finally:
            capture.release()
            writer.release()

        if error_message:
            output_path.unlink(missing_ok=True)
            update_job(job_id, status="error", message=error_message)
            return
        if frame_number == 0:
            output_path.unlink(missing_ok=True)
            update_job(job_id, status="error", message="The uploaded video did not contain readable frames.")
            return

        update_job(
            job_id,
            status="complete",
            progress=100,
            output_url=f"/static/processed/{output_filename}",
            download_url=f"/download/video/{job_id}",
            message="Analysis complete. The processed video is ready.",
        )

    @app.route("/")
    def dashboard():
        return render_template(
            "dashboard.html",
            active_page="dashboard",
            summary=database.get_summary(),
            recent_events=database.get_events(limit=6),
            recent_alerts=database.get_events(alerts_only=True, limit=4),
            camera=get_camera_state(),
            model=vision_engine.get_model_state(),
        )

    @app.route("/monitor")
    def monitor():
        return render_template(
            "monitor.html",
            active_page="monitor",
            settings=database.get_settings(),
            camera=get_camera_state(),
            model=vision_engine.get_model_state(),
        )

    @app.route("/upload")
    def upload():
        return render_template("upload.html", active_page="upload", model=vision_engine.get_model_state())

    @app.route("/history")
    def history():
        event_type = request.args.get("event_type") or None
        date_value = request.args.get("date") or None
        return render_template(
            "history.html",
            active_page="history",
            events=database.get_events(event_type, date_value),
            selected_event_type=event_type or "",
            selected_date=date_value or "",
        )

    @app.route("/alerts")
    def alerts():
        return render_template("alerts.html", active_page="alerts", alerts=database.get_events(alerts_only=True))

    @app.route("/settings")
    def settings():
        return render_template(
            "settings.html",
            active_page="settings",
            settings=database.get_settings(),
            available_classes=AVAILABLE_CLASSES,
        )

    @app.route("/api/status")
    def api_status():
        return jsonify(
            {
                "camera": get_camera_state(),
                "model": vision_engine.get_model_state(),
                "summary": database.get_summary(),
            }
        )

    @app.route("/api/camera/start", methods=["POST"])
    def start_camera():
        settings = database.get_settings()
        camera_index = int(settings.get("camera_index", 0))
        if not start_camera_worker(camera_index):
            return jsonify({"ok": False, "message": "A camera is already starting, active, or stopping."}), 409
        return jsonify({"ok": True, "message": "Camera is starting. YOLO loads when its first frame is read."}), 202

    @app.route("/api/camera/stop", methods=["POST"])
    def stop_camera():
        stop_camera_worker()
        return jsonify({"ok": True, "message": "Camera stopped."})

    @app.route("/stream/camera")
    def stream_camera():
        if get_camera_state()["status"] not in {"starting", "active"}:
            return "Start the camera before opening the video stream.", 409
        return Response(camera_frames(), mimetype="multipart/x-mixed-replace; boundary=frame")

    @app.route("/api/settings", methods=["POST"])
    def save_settings():
        payload = request.get_json(silent=True) or {}
        current = database.get_settings()
        try:
            if not isinstance(payload, dict):
                raise ValueError("Settings must be sent as a JSON object.")
            confidence = float(payload.get("confidence_threshold", current["confidence_threshold"]))
            if not 0.05 <= confidence <= 0.95:
                raise ValueError("Confidence threshold must be between 0.05 and 0.95.")
            monitored_payload = payload.get("monitored_classes", current["monitored_classes"])
            alerts_payload = payload.get("alert_classes", current["alert_classes"])
            if not isinstance(monitored_payload, list) or not isinstance(alerts_payload, list):
                raise ValueError("Detection classes must be provided as lists.")
            monitored = [item for item in monitored_payload if item in AVAILABLE_CLASSES]
            alerts = [item for item in alerts_payload if item in monitored]
            if not monitored:
                raise ValueError("Select at least one class to monitor.")
            restricted_payload = payload.get("restricted_zone", current["restricted_zone"])
            if not isinstance(restricted_payload, dict):
                raise ValueError("Restricted-zone settings must be an object.")
            enabled = restricted_payload.get("enabled", False)
            if not isinstance(enabled, bool):
                raise ValueError("Restricted-zone enabled must be true or false.")
            zone = {
                "enabled": enabled,
                "x": _normalise_zone_value(restricted_payload.get("x", 0.35)),
                "y": _normalise_zone_value(restricted_payload.get("y", 0.25)),
                "width": _normalise_zone_value(restricted_payload.get("width", 0.3)),
                "height": _normalise_zone_value(restricted_payload.get("height", 0.45)),
            }
            if zone["width"] == 0 or zone["height"] == 0:
                raise ValueError("Restricted-zone width and height must be greater than zero.")
            if zone["x"] + zone["width"] > 1 or zone["y"] + zone["height"] > 1:
                raise ValueError("Restricted zone must stay inside the frame.")
            settings_to_save = {
                "confidence_threshold": confidence,
                "monitored_classes": monitored,
                "alert_classes": alerts,
                "camera_index": max(0, min(10, int(payload.get("camera_index", current["camera_index"])))),
                "detection_interval": max(1, min(30, int(payload.get("detection_interval", current["detection_interval"])))),
                "restricted_zone": zone,
            }
        except (TypeError, ValueError) as error:
            return jsonify({"ok": False, "message": str(error)}), 400
        database.save_settings(settings_to_save)
        return jsonify({"ok": True, "message": "Settings saved.", "settings": settings_to_save})

    @app.route("/api/image", methods=["POST"])
    def analyse_image():
        image_file = request.files.get("image")
        if not image_file or not image_file.filename:
            return jsonify({"ok": False, "message": "Choose an image file first."}), 400
        if not allowed_file(image_file.filename, IMAGE_EXTENSIONS):
            return jsonify({"ok": False, "message": "Unsupported image type. Use JPG, PNG, BMP, or WEBP."}), 400
        image_path, original_name = save_upload(image_file, "image")
        image = cv2.imread(str(image_path))
        if image is None:
            image_path.unlink(missing_ok=True)
            return jsonify({"ok": False, "message": "This file could not be decoded as an image."}), 400
        try:
            result = vision_engine.process_frame(image, f"Image {original_name}", database.get_settings())
        except RuntimeError as error:
            image_path.unlink(missing_ok=True)
            return jsonify({"ok": False, "message": str(error)}), 503
        output_name = f"annotated_{uuid.uuid4().hex[:12]}.jpg"
        output_path = STATIC_DIRECTORY / "processed" / output_name
        image_path.unlink(missing_ok=True)
        if not cv2.imwrite(str(output_path), result["frame"]):
            return jsonify({"ok": False, "message": "Could not write the annotated image output."}), 500
        return jsonify(
            {
                "ok": True,
                "image_url": url_for("static", filename=f"processed/{output_name}"),
                "people_count": result["people_count"],
                "object_count": result["object_count"],
                "detections": result["detections"],
                "alerts": result["alerts"],
            }
        )

    @app.route("/api/video/upload", methods=["POST"])
    def upload_video():
        video_file = request.files.get("video")
        if not video_file or not video_file.filename:
            return jsonify({"ok": False, "message": "Choose a video file first."}), 400
        if not allowed_file(video_file.filename, VIDEO_EXTENSIONS):
            return jsonify({"ok": False, "message": "Unsupported video type. Use MP4, AVI, MOV, MKV, or WEBM."}), 400
        input_path, original_name = save_upload(video_file, "video")
        capture = cv2.VideoCapture(str(input_path))
        valid_video = (
            capture.isOpened()
            and int(capture.get(cv2.CAP_PROP_FRAME_WIDTH)) > 0
            and int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT)) > 0
        )
        capture.release()
        if not valid_video:
            input_path.unlink(missing_ok=True)
            return jsonify({"ok": False, "message": "This file could not be read as a video."}), 400
        job_id = uuid.uuid4().hex[:12]
        with jobs_lock:
            analysis_jobs[job_id] = {
                "id": job_id,
                "input_path": str(input_path),
                "original_name": original_name,
                "status": "uploaded",
                "progress": 0,
                "message": "Video uploaded. Start analysis when ready.",
                "people_count": 0,
                "object_count": 0,
                "preview_url": None,
                "output_url": None,
            }
        return jsonify({"ok": True, "job": get_job(job_id)})

    @app.route("/api/video/<job_id>/start", methods=["POST"])
    def start_video_analysis(job_id):
        with jobs_lock:
            job = analysis_jobs.get(job_id)
            if not job:
                return jsonify({"ok": False, "message": "Video job was not found. Upload it again."}), 404
            if job["status"] in {"starting", "processing"}:
                return jsonify({"ok": False, "message": "This video is already being analysed."}), 409
            if job["status"] == "complete":
                return jsonify({"ok": True, "job": job.copy()})
            job.update(status="starting", message="Starting video analysis.")
            response_job = job.copy()
        worker = threading.Thread(target=analyse_video, args=(job_id,), daemon=True)
        worker.start()
        return jsonify({"ok": True, "message": "Video analysis started.", "job": response_job})

    @app.route("/api/video/<job_id>")
    def video_status(job_id):
        job = get_job(job_id)
        if not job:
            return jsonify({"ok": False, "message": "Video job was not found."}), 404
        job.pop("input_path", None)
        return jsonify({"ok": True, "job": job, "model": vision_engine.get_model_state()})

    @app.route("/download/video/<job_id>")
    def download_video(job_id):
        job = get_job(job_id)
        if not job or not job.get("output_url"):
            return "Processed video is not available.", 404
        filename = Path(job["output_url"]).name
        output_path = STATIC_DIRECTORY / "processed" / filename
        if not output_path.exists():
            return "Processed video file is missing.", 404
        download_stem = Path(job["original_name"]).stem or "video"
        return send_file(output_path, as_attachment=True, download_name=f"analysed_{download_stem}.mp4")

    @app.route("/api/events/<int:event_id>")
    def event_detail(event_id):
        event = database.get_event(event_id)
        if not event:
            return jsonify({"ok": False, "message": "Event not found."}), 404
        if event["screenshot_path"]:
            event["screenshot_url"] = url_for("static", filename=event["screenshot_path"])
        return jsonify({"ok": True, "event": event})

    @app.route("/api/events/<int:event_id>", methods=["DELETE"])
    def delete_event(event_id):
        event = database.get_event(event_id)
        if not event:
            return jsonify({"ok": False, "message": "Event not found."}), 404
        if not database.delete_event(event_id):
            return jsonify({"ok": False, "message": "Event not found."}), 404
        delete_event_screenshot(event["screenshot_path"])
        return jsonify({"ok": True, "message": "Event deleted."})

    @app.route("/api/alerts/<int:event_id>/acknowledge", methods=["POST"])
    def acknowledge_alert(event_id):
        if not database.acknowledge_alert(event_id):
            return jsonify({"ok": False, "message": "Alert not found."}), 404
        return jsonify({"ok": True, "message": "Alert acknowledged."})

    @app.route("/export/events.csv")
    def export_events():
        rows = database.get_events(limit=100000)
        output = io.StringIO()
        fieldnames = [
            "id", "created_at", "event_type", "object_class", "confidence", "source",
            "alert_message", "screenshot_path", "track_id", "severity", "is_alert", "acknowledged",
        ]
        writer = csv.DictWriter(output, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
        return Response(
            output.getvalue(),
            mimetype="text/csv",
            headers={"Content-Disposition": "attachment; filename=surveillance_events.csv"},
        )

    @app.errorhandler(413)
    def request_too_large(_error):
        return jsonify({"ok": False, "message": "Upload is too large. The maximum file size is 250 MB."}), 413

    return app


def _normalise_zone_value(value):
    value = float(value)
    if not 0 <= value <= 1:
        raise ValueError("Restricted-zone values must be between 0 and 1.")
    return round(value, 3)


app = create_app()


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=True, threaded=True)
