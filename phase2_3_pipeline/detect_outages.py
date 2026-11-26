import json
from pathlib import Path
import cv2
import requests
from ultralytics import YOLO

from gps_interpolator import GPSSynchronizer

# --- Configuration (anchored to project root) ---
PROJECT_ROOT = Path(__file__).resolve().parent.parent
VIDEO_PATH = PROJECT_ROOT / "data" / "raw_dashcam" / "sample_night.mp4"
GPS_CSV_PATH = PROJECT_ROOT / "data" / "gps_logs" / "gps_log.csv"
WEIGHTS_PATH = PROJECT_ROOT / "models" / "best.pt"
SNAPSHOT_DIR = PROJECT_ROOT / "data" / "snapshots"
LOCAL_LOG_PATH = SNAPSHOT_DIR / "detections_log.json"

API_URL = "http://localhost:5000/api/outages"
TARGET_CLASS = "Not Working"
CONF_THRESHOLD = 0.65
PROCESS_INTERVAL_SEC = 1.0  # Analyze 1 frame per second
PREVIEW_WINDOW = False      # Set True to watch live detections in a local OpenCV window

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
VIDEO_EXTS = {".mp4", ".mov", ".avi", ".mkv"}

_cached_model = None


def get_model(weights_path: Path = WEIGHTS_PATH) -> YOLO:
    """Load and cache the YOLOv8 model so repeated uploads are fast."""
    global _cached_model
    if _cached_model is None:
        if not weights_path.exists():
            raise FileNotFoundError(f"Model weights not found at {weights_path}")
        _cached_model = YOLO(str(weights_path))
    return _cached_model


def apply_clahe(frame):
    """Lightweight low-light contrast enhancement matching Phase 1 training."""
    lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB)
    l_ch, a_ch, b_ch = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    merged = cv2.merge((clahe.apply(l_ch), a_ch, b_ch))
    return cv2.cvtColor(merged, cv2.COLOR_LAB2BGR)


def process_uploaded_media(
    input_path: Path,
    output_dir: Path,
    conf_threshold: float = CONF_THRESHOLD,
) -> dict:
    """
    Run CLAHE + YOLOv8 on an uploaded image or video and save the annotated output.
    Called by Phase 4's POST /api/detect endpoint.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    model = get_model()
    ext = input_path.suffix.lower()

    if ext in IMAGE_EXTS:
        frame = cv2.imread(str(input_path))
        if frame is None:
            raise ValueError("Could not read uploaded image.")

        enhanced = apply_clahe(frame)
        result = model(enhanced, conf=conf_threshold, verbose=False)[0]
        annotated = result.plot()

        out_name = f"annotated_{input_path.stem}.jpg"
        out_path = output_dir / out_name
        cv2.imwrite(str(out_path), annotated)

        detections = []
        for box in result.boxes:
            cls_name = model.names[int(box.cls)]
            detections.append({
                "class": cls_name,
                "confidence": round(float(box.conf), 4),
            })

        outage_count = sum(1 for d in detections if d["class"] == TARGET_CLASS)
        max_conf = max((d["confidence"] for d in detections if d["class"] == TARGET_CLASS), default=0.0)

        return {
            "media_type": "image",
            "output_filename": out_name,
            "detections": detections,
            "outage_count": outage_count,
            "max_confidence": max_conf,
        }

    elif ext in VIDEO_EXTS:
        cap = cv2.VideoCapture(str(input_path))
        if not cap.isOpened():
            raise ValueError("Could not open uploaded video.")

        fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

        out_name = f"annotated_{input_path.stem}.mp4"
        out_path = output_dir / out_name

        # Use H.264 (avc1) for inline browser playback, fallback to mp4v
        fourcc = cv2.VideoWriter_fourcc(*"avc1")
        writer = cv2.VideoWriter(str(out_path), fourcc, fps, (width, height))
        if not writer.isOpened():
            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            writer = cv2.VideoWriter(str(out_path), fourcc, fps, (width, height))

        detections = []
        frame_idx = 0

        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break

            enhanced = apply_clahe(frame)
            result = model(enhanced, conf=conf_threshold, verbose=False)[0]
            annotated = result.plot()
            writer.write(annotated)

            for box in result.boxes:
                cls_name = model.names[int(box.cls)]
                detections.append({
                    "frame": frame_idx,
                    "class": cls_name,
                    "confidence": round(float(box.conf), 4),
                })

            frame_idx += 1

        cap.release()
        writer.release()

        outage_count = sum(1 for d in detections if d["class"] == TARGET_CLASS)
        max_conf = max((d["confidence"] for d in detections if d["class"] == TARGET_CLASS), default=0.0)

        return {
            "media_type": "video",
            "output_filename": out_name,
            "detections": detections[:50],
            "outage_count": outage_count,
            "max_confidence": max_conf,
        }

    else:
        raise ValueError(f"Unsupported file type: {ext}")


def post_outage(payload: dict) -> str:
    """Send detection to Flask API; return status string."""
    try:
        resp = requests.post(API_URL, json=payload, timeout=2.0)
        if resp.status_code in (200, 201):
            return f"API {resp.status_code} ({resp.json().get('status', 'ok')})"
        return f"API HTTP {resp.status_code}"
    except requests.exceptions.RequestException:
        return "API offline (saved locally)"


def run_phase3_pipeline():
    if not VIDEO_PATH.exists():
        raise FileNotFoundError(f"Dashcam video not found: {VIDEO_PATH}")
    if not WEIGHTS_PATH.exists():
        raise FileNotFoundError(f"Trained weights not found: {WEIGHTS_PATH}")

    SNAPSHOT_DIR.mkdir(parents=True, exist_ok=True)

    model = get_model(WEIGHTS_PATH)
    gps_sync = GPSSynchronizer(GPS_CSV_PATH, sync_offset_sec=0.0)

    cap = cv2.VideoCapture(str(VIDEO_PATH))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    frame_step = max(1, int(round(fps * PROCESS_INTERVAL_SEC)))

    frame_idx = 0
    detected_events = []

    print(f"Starting Phase 3 pipeline on {VIDEO_PATH.name} ({fps:.2f} FPS, step={frame_step} frames)...")

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        if frame_idx % frame_step == 0:
            enhanced_frame = apply_clahe(frame)
            result = model(enhanced_frame, conf=CONF_THRESHOLD, verbose=False)[0]
            annotated = result.plot()

            for box in result.boxes:
                cls_id = int(box.cls)
                cls_name = model.names[cls_id]
                conf = float(box.conf)

                if cls_name == TARGET_CLASS:
                    lat, lon, t_sec = gps_sync.get_pole_coordinates(frame_idx, fps)

                    snapshot_name = f"outage_frame_{frame_idx:06d}.jpg"
                    snapshot_path = SNAPSHOT_DIR / snapshot_name
                    cv2.imwrite(str(snapshot_path), annotated)

                    payload = {
                        "latitude": lat,
                        "longitude": lon,
                        "confidence": round(conf, 4),
                        "timestamp_sec": t_sec,
                        "frame_id": frame_idx,
                        "snapshot": str(snapshot_path),
                    }

                    api_status = post_outage(payload)
                    payload["api_status"] = api_status
                    detected_events.append(payload)

                    print(
                        f"[Frame {frame_idx:5d} | {t_sec:6.2f}s] "
                        f"Outage ({conf:.2f}) -> ({lat:.6f}, {lon:.6f}) | {api_status}"
                    )

            if PREVIEW_WINDOW:
                cv2.imshow("Streetlight Outage Detection", annotated)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break

        frame_idx += 1

    cap.release()
    if PREVIEW_WINDOW:
        cv2.destroyAllWindows()

    with open(LOCAL_LOG_PATH, "w") as f:
        json.dump(detected_events, f, indent=2)

    print(f"\nPhase 3 complete. Total outages flagged: {len(detected_events)}")
    print(f"Snapshots & log saved in: {SNAPSHOT_DIR}")


if __name__ == "__main__":
    run_phase3_pipeline()