import cv2
from pathlib import Path

VIDEO_PATH = Path("data/raw_dashcam/sample_night.mp4")
OUTPUT_DIR = Path("data/extracted_frames")

def extract_frames(video_path: Path, output_dir: Path, interval_sec: float = 1.0):
    if not video_path.exists():
        raise FileNotFoundError(f"Video not found at {video_path}")

    output_dir.mkdir(parents=True, exist_ok=True)
    cap = cv2.VideoCapture(str(video_path))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    frame_step = max(1, int(round(fps * interval_sec)))

    frame_idx = 0
    saved_count = 0

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        if frame_idx % frame_step == 0:
            out_file = output_dir / f"frame_{frame_idx:06d}.jpg"
            cv2.imwrite(str(out_file), frame)
            saved_count += 1

        frame_idx += 1

    cap.release()
    print(f"Extracted {saved_count} frames to {output_dir}")

if __name__ == "__main__":
    extract_frames(VIDEO_PATH, OUTPUT_DIR, interval_sec=1.0)