import os
import sqlite3
import uuid
from datetime import datetime
from typing import Any, Dict, List, Tuple

import cv2
from flask import Flask, jsonify, render_template, request, send_from_directory
from werkzeug.utils import secure_filename

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.abspath(os.path.join(BASE_DIR, ".."))

TEMPLATE_DIR = os.path.join(BASE_DIR, "templates")
DB_PATH = os.path.join(BASE_DIR, "instance", "outages.db")
UPLOAD_DIR = os.path.join(BASE_DIR, "uploads")
OUTPUT_DIR = os.path.join(BASE_DIR, "outputs")

os.makedirs(os.path.dirname(DB_PATH), exist_ok=True)
os.makedirs(UPLOAD_DIR, exist_ok=True)
os.makedirs(OUTPUT_DIR, exist_ok=True)

IMAGE_EXTS = {"png", "jpg", "jpeg", "webp"}
VIDEO_EXTS = {"mp4", "mov", "avi", "mkv"}

WEIGHTS_CANDIDATES = [
    os.path.join(PROJECT_ROOT, "phase1_training", "runs", "streetlight", "yolov8m_outage_v1", "weights", "best.pt"),
    os.path.join(PROJECT_ROOT, "yolov8m.pt"),
]

app = Flask(__name__, template_folder=TEMPLATE_DIR)


def _get_db() -> sqlite3.Connection:
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def _init_db() -> None:
    with _get_db() as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS outages (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                status TEXT NOT NULL DEFAULT 'Active',
                severity TEXT NOT NULL DEFAULT 'Medium',
                confidence REAL NOT NULL DEFAULT 0.80,
                detections INTEGER NOT NULL DEFAULT 1,
                lat REAL NOT NULL,
                lng REAL NOT NULL,
                created_at TEXT NOT NULL
            )
            """
        )
        count = conn.execute("SELECT COUNT(*) AS cnt FROM outages").fetchone()["cnt"]
        if count == 0:
            seed_rows = [
                ("Active", "Low", 0.68, 1, 12.97680, 77.59940),
                ("Active", "Medium", 0.75, 2, 12.97660, 77.59920),
                ("Resolved", "High", 0.89, 3, 12.97630, 77.59890),
                ("Active", "Medium", 0.71, 2, 12.97610, 77.59870),
                ("In Repair", "High", 0.87, 4, 12.97580, 77.59840),
            ]
            now_str = datetime.utcnow().isoformat()
            conn.executemany(
                """
                INSERT INTO outages (status, severity, confidence, detections, lat, lng, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                [(s, sev, conf, det, lat, lng, now_str) for s, sev, conf, det, lat, lng in seed_rows],
            )
        conn.commit()


def _load_yolo_model():
    weights_path = next((p for p in WEIGHTS_CANDIDATES if os.path.exists(p)), None)
    if not weights_path:
        return None
    try:
        from ultralytics import YOLO
        return YOLO(weights_path)
    except Exception:
        return None


YOLO_MODEL = _load_yolo_model()


def _classify_box_state(frame_bgr, x1: int, y1: int, x2: int, y2: int) -> Tuple[str, float]:
    h, w = frame_bgr.shape[:2]
    cx1, cy1 = max(0, x1), max(0, y1)
    cx2, cy2 = min(w, x2), min(h, y2)
    if cx2 <= cx1 or cy2 <= cy1:
        return "unlit", 0.60
    crop = frame_bgr[cy1:cy2, cx1:cx2]
    lab = cv2.cvtColor(crop, cv2.COLOR_BGR2LAB)
    mean_l = float(lab[:, :, 0].mean())
    if mean_l >= 125.0:
        return "lit", min(0.99, round(0.65 + (mean_l - 125.0) / 150.0, 2))
    return "unlit", min(0.99, round(0.65 + (125.0 - mean_l) / 160.0, 2))


def _analyze_frame(frame_bgr) -> Tuple[Any, List[Dict[str, Any]]]:
    annotated = frame_bgr.copy()
    detections: List[Dict[str, Any]] = []

    if YOLO_MODEL is not None:
        results = YOLO_MODEL.predict(frame_bgr, verbose=False)
        for r in results:
            names = r.names or {}
            if r.boxes is None:
                continue
            for box in r.boxes:
                x1, y1, x2, y2 = [int(v) for v in box.xyxy[0].tolist()]
                conf = float(box.conf[0].item()) if box.conf is not None else 0.75
                cls_id = int(box.cls[0].item()) if box.cls is not None else -1
                raw_label = str(names.get(cls_id, "")).lower()

                if "unlit" in raw_label or "off" in raw_label or "fault" in raw_label or "broken" in raw_label:
                    state = "unlit"
                elif "lit" in raw_label or "on" in raw_label:
                    state = "lit"
                else:
                    state, lum_conf = _classify_box_state(frame_bgr, x1, y1, x2, y2)
                    conf = round((conf + lum_conf) / 2.0, 2)

                label = "Unlit Streetlight" if state == "unlit" else "Lit Streetlight"
                color = (68, 68, 239) if state == "unlit" else (129, 185, 16)
                cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2)
                cv2.putText(
                    annotated,
                    f"{label} {conf:.0%}",
                    (x1, max(18, y1 - 8)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.55,
                    color,
                    2,
                )
                detections.append(
                    {
                        "id": len(detections) + 1,
                        "state": state,
                        "label": label,
                        "confidence": round(conf, 2),
                        "bbox": [x1, y1, x2, y2],
                    }
                )
    else:
        # Fallback bright-spot / candidate analysis when custom weights are not yet trained
        gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
        blurred = cv2.GaussianBlur(gray, (9, 9), 0)
        _, thresh = cv2.threshold(blurred, 200, 255, cv2.THRESH_BINARY)
        contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for cnt in contours:
            if cv2.contourArea(cnt) < 120:
                continue
            x, y, w, h = cv2.boundingRect(cnt)
            state, conf = _classify_box_state(frame_bgr, x, y, x + w, y + h)
            label = "Unlit Streetlight" if state == "unlit" else "Lit Streetlight"
            color = (68, 68, 239) if state == "unlit" else (129, 185, 16)
            cv2.rectangle(annotated, (x, y), (x + w, y + h), color, 2)
            cv2.putText(
                annotated,
                f"{label} {conf:.0%}",
                (x, max(18, y - 8)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                color,
                2,
            )
            detections.append(
                {
                    "id": len(detections) + 1,
                    "state": state,
                    "label": label,
                    "confidence": conf,
                    "bbox": [x, y, x + w, y + h],
                }
            )

    return annotated, detections


def _process_video(input_path: str, output_path: str) -> List[Dict[str, Any]]:
    cap = cv2.VideoCapture(input_path)
    if not cap.isOpened():
        raise RuntimeError("Could not open uploaded video file.")

    fps = cap.get(cv2.CAP_PROP_FPS)
    if not fps or fps <= 0:
        fps = 20.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 640)
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 480)

    writer = None
    for codec in ("avc1", "mp4v"):
        fourcc = cv2.VideoWriter_fourcc(*codec)
        candidate = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
        if candidate.isOpened():
            writer = candidate
            break

    summary_items: List[Dict[str, Any]] = []
    frame_idx = 0

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            annotated, frame_dets = _analyze_frame(frame)
            if writer is not None:
                writer.write(annotated)

            if frame_dets and len(summary_items) < 25:
                for d in frame_dets[:3]:
                    summary_items.append(
                        {
                            "id": len(summary_items) + 1,
                            "state": d["state"],
                            "label": f"{d['label']} (Frame {frame_idx})",
                            "confidence": d["confidence"],
                            "bbox": d["bbox"],
                        }
                    )
            frame_idx += 1
    finally:
        cap.release()
        if writer is not None:
            writer.release()

    if not os.path.exists(output_path) or os.path.getsize(output_path) == 0:
        with open(input_path, "rb") as src, open(output_path, "wb") as dst:
            dst.write(src.read())

    return summary_items


def _ext(filename: str) -> str:
    return filename.rsplit(".", 1)[1].lower() if "." in filename else ""


_init_db()


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/detection-view")
def detection_view():
    return render_template("detection_view.html")


@app.route("/outputs/<path:filename>")
def serve_output_file(filename: str):
    return send_from_directory(OUTPUT_DIR, filename)


@app.route("/api/outages", methods=["GET"])
def get_outages():
    with _get_db() as conn:
        rows = conn.execute("SELECT * FROM outages ORDER BY id DESC").fetchall()
    return jsonify([dict(r) for r in rows])


@app.route("/api/detect-media", methods=["POST"])
def detect_media():
    if "file" not in request.files:
        return jsonify({"error": "No file part in request"}), 400

    file = request.files["file"]
    if not file or not file.filename:
        return jsonify({"error": "No file selected"}), 400

    ext = _ext(file.filename)
    if ext not in IMAGE_EXTS | VIDEO_EXTS:
        return jsonify({"error": f"Unsupported file type: .{ext}"}), 400

    safe_name = f"{uuid.uuid4().hex[:8]}_{secure_filename(file.filename)}"
    input_path = os.path.join(UPLOAD_DIR, safe_name)
    file.save(input_path)

    is_video = ext in VIDEO_EXTS
    out_name = f"det_{safe_name}"
    output_path = os.path.join(OUTPUT_DIR, out_name)

    try:
        if is_video:
            detections = _process_video(input_path, output_path)
        else:
            img = cv2.imread(input_path)
            if img is None:
                return jsonify({"error": "Unable to decode uploaded image"}), 400
            annotated, detections = _analyze_frame(img)
            cv2.imwrite(output_path, annotated)
    except Exception as exc:
        return jsonify({"error": str(exc)}), 500

    unlit = [d for d in detections if d.get("state") == "unlit"]
    lit = [d for d in detections if d.get("state") == "lit"]

    if unlit:
        lat_val = float(request.form.get("lat") or 12.97620)
        lng_val = float(request.form.get("lng") or 77.59900)
        avg_conf = round(sum(d.get("confidence", 0.75) for d in unlit) / len(unlit), 2)
        severity = "High" if len(unlit) >= 2 else "Medium"
        with _get_db() as conn:
            conn.execute(
                """
                INSERT INTO outages (status, severity, confidence, detections, lat, lng, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                ("Active", severity, avg_conf, len(unlit), lat_val, lng_val, datetime.utcnow().isoformat()),
            )
            conn.commit()

    return jsonify(
        {
            "filename": file.filename,
            "media_type": "video" if is_video else "image",
            "output_url": f"/outputs/{out_name}",
            "unlit_count": len(unlit),
            "lit_count": len(lit),
            "unlit_streetlights": unlit,
            "lit_streetlights": lit,
        }
    )


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host="127.0.0.1", port=port, debug=True)