import csv
from pathlib import Path
import cv2

VIDEO_PATH = Path("data/raw_dashcam/sample_night.mp4")
OUTPUT_CSV = Path("data/gps_logs/gps_log.csv")

def generate_mock_gps(
    video_path: Path,
    output_csv: Path,
    start_lat: float = 12.971600,
    start_lon: float = 77.594600,
    speed_kmh: float = 36.0,
):
    if not video_path.exists():
        raise FileNotFoundError(f"Video not found at {video_path}")

    cap = cv2.VideoCapture(str(video_path))
    fps = cap.get(cv2.CAP_PROP_FPS)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()

    if fps <= 0 or total_frames <= 0:
        raise ValueError("Could not read valid FPS or frame count from video.")

    duration_sec = int(total_frames / fps) + 2  # +2s buffer for interpolation
    speed_mps = speed_kmh / 3.6
    # Approximate northward movement: 1 degree latitude ≈ 111,111 meters
    lat_step_per_sec = speed_mps / 111111.0
    lon_step_per_sec = 0.000015  # Slight diagonal street angle

    output_csv.parent.mkdir(parents=True, exist_ok=True)
    with open(output_csv, mode="w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["timestamp_sec", "latitude", "longitude", "speed_kmh"])
        for t in range(duration_sec + 1):
            lat = start_lat + (t * lat_step_per_sec)
            lon = start_lon + (t * lon_step_per_sec)
            writer.writerow([t, round(lat, 6), round(lon, 6), speed_kmh])

    print(f"Video: {total_frames} frames @ {fps:.2f} FPS (~{duration_sec - 2}s)")
    print(f"Generated 1 Hz GPS log saved to: {output_csv}")

if __name__ == "__main__":
    generate_mock_gps(VIDEO_PATH, OUTPUT_CSV)