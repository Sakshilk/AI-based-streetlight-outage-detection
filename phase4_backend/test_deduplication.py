import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "phase4_backend"))
from deduplication import haversine_meters


def test_haversine_within_10m():
    # Two points ~5.5 meters apart
    d = haversine_meters(12.971600, 77.594600, 12.971650, 77.594600)
    assert d < 10.0, f"Expected < 10m, got {d:.2f}m"
    print(f"Nearby test passed: {d:.2f}m (< 10m)")


def test_haversine_outside_10m():
    # Two points ~55.6 meters apart
    d = haversine_meters(12.971600, 77.594600, 12.972100, 77.594600)
    assert d > 10.0, f"Expected > 10m, got {d:.2f}m"
    print(f"Distinct pole test passed: {d:.2f}m (> 10m)")


if __name__ == "__main__":
    test_haversine_within_10m()
    test_haversine_outside_10m()