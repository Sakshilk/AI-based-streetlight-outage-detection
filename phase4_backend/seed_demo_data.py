"""
seed_demo_data.py
-----------------
Populates the SQLite database with 20 realistic demo streetlight outage
records spread across the Koramangala / HSR Layout corridor in Bengaluru.
Run once before starting the Flask server to pre-populate the dashboard.

Usage:
    cd phase4_backend
    python seed_demo_data.py
"""

import sys
from pathlib import Path
from datetime import datetime, timezone, timedelta
import random

# Allow running from project root too
sys.path.insert(0, str(Path(__file__).resolve().parent))

from app import app, db
from models import Outage
from deduplication import compute_severity

# ------------------------------------------------------------------
# DEMO OUTAGE LOCATIONS  (lat, lon, label for readability)
# All within a ~1 km stretch of the dashcam route in Bengaluru
# ------------------------------------------------------------------
DEMO_LOCATIONS = [
    (12.9719, 77.5949, "Active",    0.91, 4),   # High – 4 verifications
    (12.9722, 77.5951, "Active",    0.78, 2),   # Medium
    (12.9725, 77.5954, "Active",    0.67, 1),   # Low – newly spotted
    (12.9727, 77.5956, "In Repair", 0.88, 3),   # High – crew dispatched
    (12.9730, 77.5958, "In Repair", 0.74, 2),   # Medium
    (12.9733, 77.5961, "Resolved",  0.95, 5),   # High – already fixed
    (12.9735, 77.5963, "Active",    0.82, 3),   # High
    (12.9738, 77.5965, "Active",    0.69, 1),   # Low
    (12.9741, 77.5968, "Active",    0.76, 2),   # Medium
    (12.9743, 77.5970, "In Repair", 0.90, 4),   # High
    (12.9746, 77.5973, "Resolved",  0.85, 3),   # High – fixed
    (12.9748, 77.5975, "Resolved",  0.72, 2),   # Medium – fixed
    (12.9751, 77.5977, "Active",    0.93, 5),   # High – critical
    (12.9753, 77.5980, "Active",    0.66, 1),   # Low
    (12.9756, 77.5982, "Active",    0.80, 3),   # High
    (12.9758, 77.5984, "In Repair", 0.87, 4),   # High
    (12.9761, 77.5987, "Active",    0.71, 2),   # Medium
    (12.9763, 77.5989, "Resolved",  0.89, 3),   # High – fixed
    (12.9766, 77.5992, "Active",    0.75, 2),   # Medium
    (12.9768, 77.5994, "Active",    0.68, 1),   # Low
]

SNAPSHOT_NAMES = [
    "outage_frame_000120.jpg",
    "outage_frame_000360.jpg",
    "outage_frame_000600.jpg",
    None,
    "outage_frame_000840.jpg",
    None,
    "outage_frame_001080.jpg",
    "outage_frame_001320.jpg",
    None,
    "outage_frame_001560.jpg",
    None,
    "outage_frame_001800.jpg",
    "outage_frame_002040.jpg",
    None,
    "outage_frame_002280.jpg",
    "outage_frame_002520.jpg",
    None,
    "outage_frame_002760.jpg",
    "outage_frame_003000.jpg",
    None,
]


def seed():
    with app.app_context():
        existing = Outage.query.count()
        if existing > 0:
            print(f"Database already has {existing} outage(s). Clearing and re-seeding...")
            Outage.query.delete()
            db.session.commit()

        now = datetime.now(timezone.utc)
        created = 0

        for i, (lat, lon, status, conf, verif) in enumerate(DEMO_LOCATIONS):
            # Stagger first_seen timestamps over the last 48 hours for realism
            hours_ago = random.uniform(0.5, 48.0)
            first_seen = now - timedelta(hours=hours_ago)
            last_seen = first_seen + timedelta(minutes=random.uniform(5, 120))
            if last_seen > now:
                last_seen = now

            snap = SNAPSHOT_NAMES[i] if i < len(SNAPSHOT_NAMES) else None

            outage = Outage(
                latitude=lat,
                longitude=lon,
                confidence=round(conf, 4),
                status=status,
                severity=compute_severity(verif, conf),
                verification_count=verif,
                snapshot=snap,
                frame_id=120 * (i + 1),
                timestamp_sec=round(2.0 * (i + 1), 2),
                first_seen_at=first_seen.replace(tzinfo=None),
                last_seen_at=last_seen.replace(tzinfo=None),
            )
            db.session.add(outage)
            created += 1

        db.session.commit()
        print(f"\n✅  Seeded {created} demo outages into the database.")

        # Summary
        from sqlalchemy import func
        counts = db.session.query(Outage.status, func.count()).group_by(Outage.status).all()
        for status, count in sorted(counts):
            print(f"   {status:<12}: {count}")

        print("\nRun the backend with:")
        print("   cd phase4_backend && python app.py")
        print("Then open: http://localhost:5000\n")


if __name__ == "__main__":
    seed()
