import cv2
import time
import sqlite3
import threading
from collections import deque
from datetime import datetime
from ultralytics import YOLO

class SmartSurveillance:
    """Captures frames, runs YOLO inference and stores detection events."""

    TARGET_CLASSES = {"person", "car", "motorcycle", "bus", "truck"}

    def __init__(self, source=0, model_name="yolov8n.pt", confidence=0.45,
                 database="detections.db"):
        self.source = source
        self.confidence = confidence
        self.model = YOLO(model_name)  # Downloads pretrained weights on first run.
        self.cap = cv2.VideoCapture(source)
        self.running = True
        self.lock = threading.Lock()
        self.events = deque(maxlen=100)
        self.db = sqlite3.connect(database, check_same_thread=False)
        self.db.execute("""
            CREATE TABLE IF NOT EXISTS detections (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                detected_at TEXT NOT NULL,
                label TEXT NOT NULL,
                confidence REAL NOT NULL
            )
        """)
        self.db.commit()
        self.last_saved = {}

    def read_and_process(self):
        ok, frame = self.cap.read()
        if not ok:
            time.sleep(0.05)
            return None

        start = time.perf_counter()
        results = self.model.predict(frame, conf=self.confidence, verbose=False)
        annotated = frame.copy()
        current = []

        for result in results:
            for box in result.boxes:
                class_id = int(box.cls[0])
                label = self.model.names[class_id]
                score = float(box.conf[0])
                if label not in self.TARGET_CLASSES:
                    continue

                x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
                cv2.rectangle(annotated, (x1, y1), (x2, y2), (0, 220, 0), 2)
                cv2.putText(annotated, f"{label} {score:.2f}",
                            (x1, max(20, y1 - 8)), cv2.FONT_HERSHEY_SIMPLEX,
                            0.6, (0, 220, 0), 2)
                current.append({"label": label, "confidence": round(score, 3)})
                self._save_event(label, score)

        elapsed = time.perf_counter() - start
        fps = 1.0 / elapsed if elapsed > 0 else 0
        cv2.putText(annotated, f"Inference FPS: {fps:.1f}",
                    (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 220, 255), 2)
        with self.lock:
            self.events.appendleft({
                "time": datetime.now().isoformat(timespec="seconds"),
                "detections": current,
                "fps": round(fps, 2)
            })
        return annotated

    def _save_event(self, label, confidence):
        # Avoid writing the same class to SQLite on every frame.
        now = time.time()
        if now - self.last_saved.get(label, 0) < 3:
            return
        self.last_saved[label] = now
        with self.lock:
            self.db.execute(
                "INSERT INTO detections(detected_at, label, confidence) VALUES (?, ?, ?)",
                (datetime.now().isoformat(timespec="seconds"), label, confidence)
            )
            self.db.commit()

    def get_stats(self):
        with self.lock:
            rows = self.db.execute(
                "SELECT label, COUNT(*) FROM detections GROUP BY label"
            ).fetchall()
            total = self.db.execute("SELECT COUNT(*) FROM detections").fetchone()[0]
            latest = self.events[0] if self.events else {}
        return {"total_events": total,
                "counts_by_class": {label: count for label, count in rows},
                "latest_frame": latest}

    def get_recent_events(self, limit=20):
        with self.lock:
            rows = self.db.execute(
                "SELECT id, detected_at, label, confidence FROM detections "
                "ORDER BY id DESC LIMIT ?", (limit,)
            ).fetchall()
        return [{"id": r[0], "time": r[1], "label": r[2],
                 "confidence": r[3]} for r in rows]

    def stop(self):
        self.running = False
        if self.cap:
            self.cap.release()
        self.db.close()
