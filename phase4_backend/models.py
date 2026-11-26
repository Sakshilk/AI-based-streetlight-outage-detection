from datetime import datetime, timezone
from flask_sqlalchemy import SQLAlchemy

db = SQLAlchemy()


class Outage(db.Model):
    __tablename__ = "outages"

    id = db.Column(db.Integer, primary_key=True)
    latitude = db.Column(db.Float, nullable=False)
    longitude = db.Column(db.Float, nullable=False)
    confidence = db.Column(db.Float, nullable=False, default=0.0)
    status = db.Column(db.String(20), nullable=False, default="Active")      # Active, In Repair, Resolved
    severity = db.Column(db.String(20), nullable=False, default="Medium")    # Low, Medium, High
    verification_count = db.Column(db.Integer, nullable=False, default=1)
    snapshot = db.Column(db.String(255), nullable=True)
    frame_id = db.Column(db.Integer, nullable=True)
    timestamp_sec = db.Column(db.Float, nullable=True)
    first_seen_at = db.Column(db.DateTime, default=lambda: datetime.now(timezone.utc))
    last_seen_at = db.Column(db.DateTime, default=lambda: datetime.now(timezone.utc))

    def to_dict(self):
        return {
            "id": self.id,
            "latitude": self.latitude,
            "longitude": self.longitude,
            "confidence": self.confidence,
            "status": self.status,
            "severity": self.severity,
            "verification_count": self.verification_count,
            "snapshot": self.snapshot,
            "frame_id": self.frame_id,
            "timestamp_sec": self.timestamp_sec,
            "first_seen_at": self.first_seen_at.isoformat() if self.first_seen_at else None,
            "last_seen_at": self.last_seen_at.isoformat() if self.last_seen_at else None,
        }