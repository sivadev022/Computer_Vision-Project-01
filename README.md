# AI-Powered Smart Surveillance and Object Detection System

A local computer-vision project that uses a Flask dashboard, Ultralytics YOLO, OpenCV, and SQLite to monitor a webcam or recorded media. It is designed as a practical student project: the detection results, alerts, counters, and database records all come from actual model inference rather than seeded data.

## Problem statement

Reviewing long camera recordings manually is slow, and a normal webcam feed does not provide structured information about objects or events. This project adds object detection, simple person tracking, configurable alert rules, and searchable history to a local camera or video source.

## Objectives

- Detect common COCO objects in webcam frames, uploaded videos, and optional images.
- Draw labels, confidence scores, and person track IDs directly on media.
- Record useful detections and rule-triggered alerts in SQLite.
- Alert on selected object classes and person entry into a defined restricted zone.
- Provide an understandable browser dashboard for live operation and review.

## Technologies used

- Python and Flask for the local web server and routes
- Ultralytics YOLO11 nano (`yolo11n.pt`) for pretrained object detection
- OpenCV for camera capture, annotation, image/video I/O, and output video creation
- SQLite for persistent settings, events, and alert acknowledgement state
- HTML, CSS, and plain JavaScript for the dashboard

## System architecture

```text
Webcam / image / video
          |
       OpenCV frames
          |
 YOLO detection + centroid person tracker
          |
 annotations + rule checks + SQLite events
          |
 Flask camera worker, API, and dashboard pages
```

The model is loaded only on the first actual analysis request. Ultralytics downloads `yolo11n.pt` automatically at that point if it is not already available locally. The UI shows the loading state or a clear error when the model cannot be downloaded or loaded. The live camera is owned by one background worker, which shares its latest JPEG frame with browser streams so separate browser requests do not compete for the same webcam.

## Features

- Live local webcam monitoring with start/stop controls, camera error reporting, FPS, current people count, object count, and annotated MJPEG video.
- YOLO object labels, confidence scores, and bounding boxes.
- Basic centroid tracking for detected people. IDs are stable while a person remains close between frames; this is not long-term re-identification.
- Configurable confidence threshold, camera index, monitored classes, alert classes, and inference interval.
- A normalised restricted zone for person-entry alerts. Zone entry captures an annotated screenshot.
- Video upload, background frame processing, progress updates, live annotated-frame preview, processed MP4 playback, and download.
- Optional still-image upload and annotated detection result.
- SQLite history with filters, detail modal, record/screenshot deletion, CSV export, alert severity, and acknowledgement.

## How object detection works

`vision.py` sends each selected frame to the COCO-pretrained YOLO model. Predictions below the configured confidence threshold are removed. The selected monitored classes are then drawn on the OpenCV frame and stored as detections with a cooldown, so the database is not flooded with the same object on every frame.

For people, a simple centroid tracker matches each current box to the closest recent box. It is easy to understand and helps avoid treating the same visible person as new in every frame. Fast movement, occlusion, or a crowded scene can still change a track ID.

## Alert rules

An alert is generated only when the detector sees a configured alert class, or when a currently tracked person's bounding-box centre enters an enabled restricted zone. Object alerts are medium severity. Restricted-zone entry is high severity and saves a screenshot in `static/events/`.

This system reports visible objects and simple zone entry. It does not identify crimes, recognise people, or infer a person's intentions.

## Installation

From this project directory:

```bash
python3 --version  # Python 3.10 or later is required
python3 -m venv venv
source venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

On Windows PowerShell, activate with:

```powershell
venv\Scripts\Activate.ps1
```

The first detection needs internet access if the YOLO weights are not already available locally. After the weights download, Ultralytics reuses the local file. If the first download is blocked, the application remains available and reports the model error in the monitor/dashboard instead of inventing detection results.

## Run the application

```bash
python app.py
```

Open `http://127.0.0.1:5000` in a browser. SQLite creates `surveillance.db` automatically the first time the app starts.

## Usage

### Webcam

1. Open **Settings** and select the appropriate camera index (normally `0`).
2. Choose monitored classes and alert classes, then save.
3. Open **Live monitor** and select **Start camera**.
4. Allow camera permissions if your operating system or browser requests them.
5. Confirm that boxes, labels, FPS, and counts update. Use **Stop** before closing the page.

### Restricted zone

1. On **Settings**, enable the restricted zone.
2. Set `x`, `y`, `width`, and `height` as values between `0` and `1`; their sums must remain within the frame.
3. Save the settings, then start a stream. The blue rectangle identifies the zone.
4. A person entering the rectangle produces a high-severity alert and screenshot.

### Video or image

1. Open **Analyse files**.
2. Upload a supported video and click **Start analysis**, or choose an image and select **Run detection**.
3. For video, the page reports progress and shows a latest processed frame while the background worker writes an annotated MP4.
4. View or download the MP4 when processing completes. Open **Detection history** or **Alerts** to review actual logged events.

## SQLite data

`surveillance.db` is created automatically when the application starts. It contains two tables:

- `settings` stores the saved confidence threshold, selected classes, camera index, frame interval, and restricted-zone configuration as JSON values.
- `events` stores detections and restricted-zone alerts with a timestamp, source, confidence, optional track ID, severity, acknowledgement state, and optional screenshot path.

The dashboard totals and CSV export are calculated from these stored event records; they are not sample statistics. Settings are read again when the application restarts. Video jobs themselves are intentionally in memory, so an in-progress video must be uploaded again after a server restart.

## Project structure

```text
app.py                 Flask routes, streaming, uploads, and video worker
vision.py              YOLO inference, annotation, tracking, and rule checks
database.py            SQLite schema, settings, event, and export helpers
templates/             Flask dashboard pages
static/css/style.css   Dark dashboard styling
static/js/app.js       Browser controls and API calls
static/events/         Restricted-zone screenshots (created at runtime)
static/processed/      Annotated output images/videos (created at runtime)
uploads/               Uploaded media (created at runtime)
requirements.txt       Python dependencies
```

## Troubleshooting

- **`Ultralytics is not installed`**: activate the virtual environment and run `pip install -r requirements.txt` again.
- **Model load error / download error**: check the internet connection for the first download, then restart the stream or analysis. The model status message contains the underlying error.
- **Model downloaded but still not found**: run `python app.py` from this project directory so Ultralytics can find the local `yolo11n.pt` file, or allow it to download the file again.
- **Camera unavailable**: close Zoom/Meet/Photo Booth or another app using the camera, grant Terminal/Python camera permissions in system settings, and try camera index `1` or `2`.
- **Video cannot be read or output cannot be created**: use a standard H.264 MP4 input. OpenCV's available codecs differ by operating system.
- **No detections**: lower the confidence threshold carefully, confirm the needed class is selected on Settings, and ensure the object is one of the pretrained model's known classes.

## Limitations and future improvements

- The included tracker is centroid based. It can lose IDs during occlusion or when people cross paths; a dedicated tracker such as ByteTrack would improve this.
- Detection is limited to the YOLO model's pretrained COCO categories and quality depends on lighting, image resolution, and camera angle.
- Video processing runs in one local background thread. Large files will take time and are not intended for concurrent production workloads.
- A processed video is written as MP4 when the local OpenCV build supports the `mp4v` encoder. The interface reports a clear error if that encoder is unavailable.
- The project has no authentication or cloud notifications because it is designed for a local laptop demonstration.
- Future work could add multiple simultaneous camera workers, configurable email/webhook alerts, a timeline chart, and a more robust tracker.
