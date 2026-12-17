from flask import Flask, jsonify, render_template, Response
from detector import SmartSurveillance
import threading
import cv2

app = Flask(__name__)
system = SmartSurveillance(source=0, model_name="yolov8n.pt", confidence=0.45)
lock = threading.Lock()
latest_frame = None

def camera_worker():
    global latest_frame
    while system.running:
        frame = system.read_and_process()
        if frame is None:
            continue
        with lock:
            latest_frame = frame

@app.route("/")
def home():
    return render_template("index.html")

@app.route("/video_feed")
def video_feed():
    def generate():
        while True:
            with lock:
                frame = None if latest_frame is None else latest_frame.copy()
            if frame is None:
                continue
            ok, buffer = cv2.imencode(".jpg", frame)
            if ok:
                yield (b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" +
                       buffer.tobytes() + b"\r\n")
    return Response(generate(), mimetype="multipart/x-mixed-replace; boundary=frame")

@app.route("/api/stats")
def stats():
    return jsonify(system.get_stats())

@app.route("/api/recent")
def recent():
    return jsonify(system.get_recent_events(limit=20))

if __name__ == "__main__":
    worker = threading.Thread(target=camera_worker, daemon=True)
    worker.start()
    try:
        app.run(host="127.0.0.1", port=5000, threaded=True, use_reloader=False)
    finally:
        system.stop()
