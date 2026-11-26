import csv
from pathlib import Path
import cv2
import numpy as np

VIDEO_OUT = Path("data/raw_dashcam/sample_night.mp4")
GPS_OUT = Path("data/gps_logs/gps_log.csv")

VIDEO_OUT.parent.mkdir(parents=True, exist_ok=True)
GPS_OUT.parent.mkdir(parents=True, exist_ok=True)

width, height, fps, duration_sec = 1280, 720, 30.0, 15
total_frames = int(fps * duration_sec)

fourcc = cv2.VideoWriter_fourcc(*"mp4v")
writer = cv2.VideoWriter(str(VIDEO_OUT), fourcc, fps, (width, height))

for i in range(total_frames):
    frame = np.full((height, width, 3), (12, 14, 22), dtype=np.uint8)

    # Road polygon
    road = np.array([[0, height], [width, height], [820, 380], [460, 380]], np.int32)
    cv2.fillPoly(frame, [road], (28, 30, 38))

    # Moving dashed lane line
    offset = (i * 12) % 80
    for y in range(400 + offset, height, 80):
        cv2.line(frame, (width // 2, y), (width // 2, min(y + 35, height)), (180, 180, 170), 4)

    # Moving streetlight poles (alternating lit and unlit)
    for p in range(3):
        t = ((i + p * 150) % 450) / 450.0
        px = int(830 + t * 380)
        py_base = int(380 + t * 300)
        pole_h = int(110 + t * 180)
        cv2.line(frame, (px, py_base), (px, py_base - pole_h), (80, 85, 95), 4)

        is_working = (p % 2 == 0)
        if is_working:
            cv2.circle(frame, (px - 15, py_base - pole_h), int(14 + t * 14), (160, 235, 255), -1)
        else:
            cv2.circle(frame, (px - 15, py_base - pole_h), int(8 + t * 8), (45, 45, 55), -1)

    writer.write(frame)

writer.release()

# Generate matching 1 Hz GPS log
start_lat, start_lon = 12.971600, 77.594600
with open(GPS_OUT, "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["timestamp_sec", "latitude", "longitude", "speed_kmh"])
    for sec in range(duration_sec + 3):
        w.writerow([sec, round(start_lat + sec * 0.00009, 6), round(start_lon + sec * 0.000015, 6), 36.0])

print(f"Created {VIDEO_OUT} ({total_frames} frames) and {GPS_OUT}")