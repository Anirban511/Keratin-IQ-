"""
app/schemas/__init__.py
Pydantic schemas: define the SHAPE of every request and response.

These give automatic validation (bad input -> 422 with a clear error) and
auto-generated OpenAPI docs. Separating DB models (SQLAlchemy) from API
schemas (Pydantic) is standard practice -- the API contract is decoupled
from the storage layer.
"""

from datetime import datetime
from typing import Optional, Dict, List
from pydantic import BaseModel, EmailStr, Field


# ── auth ────────────────────────────────────────────────────────────────────

class UserCreate(BaseModel):
    email: EmailStr
    password: str = Field(min_length=6, max_length=128)
    full_name: Optional[str] = None


class UserLogin(BaseModel):
    email: EmailStr
    password: str


class UserOut(BaseModel):
    id: str
    email: EmailStr
    full_name: Optional[str]
    created_at: datetime

    class Config:
        from_attributes = True


class Token(BaseModel):
    access_token: str
    token_type: str = "bearer"
    user: UserOut


# ── scans ───────────────────────────────────────────────────────────────────

class RecommendationItem(BaseModel):
    category: str
    name: str
    brand: str
    price: float
    fit_score: float
    reasons: List[str]


class KeratinBreakdown(BaseModel):
    score: float
    thickness: float
    cuticle: float
    breakage: float
    source: str  # "opencv" (real) or "stub"


class ScanResult(BaseModel):
    id: str
    predicted_class: str
    predicted_display: str
    confidence: float
    risk: str
    keratin_score: Optional[float]
    keratin: Optional[KeratinBreakdown]
    probabilities: Dict[str, float]
    needs_dermatologist: bool
    recommendation: Dict
    created_at: datetime

    class Config:
        from_attributes = True


class ScanSummary(BaseModel):
    """Lightweight version for the history list."""
    id: str
    predicted_class: str
    predicted_display: str
    confidence: float
    risk: str
    created_at: datetime

    class Config:
        from_attributes = True


# ── analytics ─────────────────────────────────────────────────────────────────

class PerClassStat(BaseModel):
    condition: str
    count: int
    avg_confidence: float


class AnalyticsResponse(BaseModel):
    total_scans: int
    distribution: Dict[str, float]
    mean_confidence: float
    low_confidence_share: float
    per_class: List[PerClassStat]
