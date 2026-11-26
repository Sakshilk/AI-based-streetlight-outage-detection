import math
from pathlib import Path
import cv2
import numpy as np
import pandas as pd


class GPSSynchronizer:
    def __init__(self, gps_csv_path: str | Path, sync_offset_sec: float = 0.0):
        """
        Args:
            gps_csv_path: Path to CSV with columns: timestamp_sec, latitude, longitude
            sync_offset_sec: Shift (in seconds) if GPS logger started before/after video.
                             Positive if GPS started earlier than video.
        """
        self.gps_df = pd.read_csv(gps_csv_path).sort_values("timestamp_sec").reset_index(drop=True)
        required_cols = {"timestamp_sec", "latitude", "longitude"}
        if not required_cols.issubset(self.gps_df.columns):
            raise ValueError(f"GPS CSV must contain columns: {required_cols}")
        self.sync_offset_sec = sync_offset_sec

    def _estimate_heading_rad(self, target_time: float) -> float:
        """Estimate vehicle heading in radians using neighboring GPS points."""
        times = self.gps_df["timestamp_sec"].values
        idx = int(np.searchsorted(times, target_time))
        i0 = max(0, min(idx - 1, len(times) - 2))
        i1 = i0 + 1

        lat1, lon1 = self.gps_df.loc[i0, ["latitude", "longitude"]]
        lat2, lon2 = self.gps_df.loc[i1, ["latitude", "longitude"]]

        d_lat = lat2 - lat1
        d_lon = (lon2 - lon1) * math.cos(math.radians(lat1))
        return math.atan2(d_lon, d_lat)  # 0 rad = North, pi/2 = East

    def get_pole_coordinates(
        self,
        frame_number: int,
        fps: float,
        pole_lead_distance_m: float = 12.0,
    ) -> tuple[float, float, float]:
        """Return (latitude, longitude, synced_time_sec) for a given video frame."""
        frame_time = (frame_number / fps) + self.sync_offset_sec

        # Clamp to GPS log bounds to prevent extrapolation errors
        t_min = float(self.gps_df["timestamp_sec"].min())
        t_max = float(self.gps_df["timestamp_sec"].max())
        clamped_time = max(t_min, min(frame_time, t_max))

        vehicle_lat = float(np.interp(clamped_time, self.gps_df["timestamp_sec"], self.gps_df["latitude"]))
        vehicle_lon = float(np.interp(clamped_time, self.gps_df["timestamp_sec"], self.gps_df["longitude"]))

        # Apply forward offset along vehicle heading
        heading = self._estimate_heading_rad(clamped_time)
        meters_per_deg_lat = 111111.0
        meters_per_deg_lon = 111111.0 * math.cos(math.radians(vehicle_lat))

        pole_lat = vehicle_lat + (pole_lead_distance_m * math.cos(heading)) / meters_per_deg_lat
        pole_lon = vehicle_lon + (pole_lead_distance_m * math.sin(heading)) / meters_per_deg_lon

        return round(pole_lat, 6), round(pole_lon, 6), round(clamped_time, 2)


def verify_phase2_sync(video_path: Path, gps_csv_path: Path):
    """Quick sanity check confirming video frames map cleanly to GPS coordinates."""
    cap = cv2.VideoCapture(str(video_path))
    fps = cap.get(cv2.CAP_PROP_FPS)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cap.release()

    sync = GPSSynchronizer(gps_csv_path)
    print(f"Video Resolution: {width}x{height} | FPS: {fps:.2f} | Total Frames: {total_frames}")
    print(f"GPS Rows Loaded : {len(sync.gps_df)} (0s to {sync.gps_df['timestamp_sec'].max()}s)\n")

    # Test 5 evenly spaced sample frames across the video
    for frame_idx in np.linspace(0, total_frames - 1, 5, dtype=int):
        lat, lon, t_sec = sync.get_pole_coordinates(int(frame_idx), fps)
        print(f"Frame {frame_idx:5d} ({t_sec:6.2f}s) -> Pole GPS: ({lat:.6f}, {lon:.6f})")


if __name__ == "__main__":
    verify_phase2_sync(
        Path("data/raw_dashcam/sample_night.mp4"),
        Path("data/gps_logs/gps_log.csv"),
    )