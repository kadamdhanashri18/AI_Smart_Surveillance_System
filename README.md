# AI Smart Surveillance System

A portfolio project demonstrating Python, OpenCV, YOLO object detection, threaded video processing, a Flask dashboard, REST endpoints and SQLite event logging.

## Features
- Reads a webcam stream (camera index 0).
- Runs YOLO object detection on frames.
- Draws bounding boxes and confidence scores.
- Displays a live MJPEG stream in a browser.
- Exposes JSON endpoints: `/api/stats` and `/api/recent`.
- Stores detection events in SQLite, with a short per-class cooldown to reduce duplicate writes.

## Setup (Windows PowerShell)

```powershell
py -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python app.py
```

Open http://127.0.0.1:5000 in your browser. The first run may download `yolov8n.pt` weights and requires internet access. Allow camera access and close other apps using the webcam.

## Use a video file instead of webcam
In `app.py`, change:
```python
system = SmartSurveillance(source=0, model_name="yolov8n.pt", confidence=0.45)
```
to:
```python
system = SmartSurveillance(source="sample.mp4", model_name="yolov8n.pt", confidence=0.45)
```
Place `sample.mp4` in the project folder.

## API examples
- `GET /api/stats` — total logged events and counts by class.
- `GET /api/recent` — latest 20 detection events.

## Important limitations
- This is an educational prototype, not a production security system.
- Webcam index `0` is used by default. RTSP camera URLs depend on camera/network configuration.
- For a real deployment, add authentication, HTTPS, access controls, reconnect logic, structured logging, and robust camera lifecycle management.
- The current implementation uses a single inference worker. For multiple cameras, use bounded queues and a worker per stream or a controlled inference pool.
- FPS shown is approximate inference throughput for the current frame, not end-to-end camera latency.

## Suggested advanced extensions
1. Add RTSP input and reconnect handling.
2. Add a bounded frame queue with a drop-oldest policy to control latency.
3. Add object tracking (e.g. ByteTrack) to count unique tracked objects.
4. Add WebSocket push updates for dashboard events.
5. Add multiprocessing for multiple independent camera streams.
6. Add unit tests and benchmark latency/FPS at different resolutions.

## Interview explanation
"The system captures frames using OpenCV, sends each frame to a pretrained YOLO model, filters detections to selected classes, draws bounding boxes, and streams the annotated frames through a Flask MJPEG endpoint. Detection events are stored in SQLite and exposed through REST endpoints. A background thread keeps camera processing separate from Flask request handling."
