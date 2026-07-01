"""
app/models/scan.py
Scan table: one row per image a user analyzes.

Stores the prediction result + the recommendation so a user can view their
scan history. This is the "data asset" -- structured records of every scan,
which is also what the analytics endpoints aggregate over.
"""

import uuid
import json
from datetime import datetime, timezone
from sqlalchemy import Column, String, DateTime, Float, ForeignKey, Text
from sqlalchemy.orm import relationship

from app.core.database import Base


def _uuid() -> str:
    return str(uuid.uuid4())


class Scan(Base):
    __tablename__ = "scans"

    id = Column(String, primary_key=True, default=_uuid)
    user_id = Column(String, ForeignKey("users.id"), index=True, nullable=False)

    # prediction result
    predicted_class = Column(String, nullable=False)
    confidence = Column(Float, nullable=False)
    risk = Column(String, nullable=False)
    keratin_score = Column(Float, nullable=True)

    # JSON blobs (stored as text for SQLite portability)
    _probabilities = Column("probabilities", Text, nullable=True)
    _recommendation = Column("recommendation", Text, nullable=True)
    _keratin = Column("keratin", Text, nullable=True)

    created_at = Column(DateTime, default=lambda: datetime.now(timezone.utc), index=True)

    user = relationship("User", back_populates="scans")

    # ── JSON helpers (transparent dict <-> text) ──────────────────────────────
    @property
    def probabilities(self) -> dict:
        return json.loads(self._probabilities) if self._probabilities else {}

    @probabilities.setter
    def probabilities(self, value: dict):
        self._probabilities = json.dumps(value)

    @property
    def recommendation(self) -> dict:
        return json.loads(self._recommendation) if self._recommendation else {}

    @recommendation.setter
    def recommendation(self, value: dict):
        self._recommendation = json.dumps(value)

    @property
    def keratin(self) -> dict:
        return json.loads(self._keratin) if self._keratin else {}

    @keratin.setter
    def keratin(self, value: dict):
        self._keratin = json.dumps(value)
