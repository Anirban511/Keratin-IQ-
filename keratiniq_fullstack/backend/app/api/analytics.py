"""
app/api/analytics.py
Analytics route: descriptive stats over the user's real scan history.

No simulated data -- this aggregates the scans table. Answers: how many scans,
which conditions are most common, average confidence, and where the model is
unsure. This is the honest, defensible analytics layer.
"""

from fastapi import APIRouter, Depends
from sqlalchemy.orm import Session
from collections import Counter

from app.core.database import get_db
from app.models.user import User
from app.models.scan import Scan
from app.api.deps import get_current_user
from app.schemas import AnalyticsResponse, PerClassStat
from app.services.ml_service import CLASS_DISPLAY


router = APIRouter(prefix="/analytics", tags=["analytics"])


@router.get("", response_model=AnalyticsResponse)
def analytics(
    user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    """Aggregate descriptive analytics over the authenticated user's scans."""
    scans = db.query(Scan).filter(Scan.user_id == user.id).all()
    total = len(scans)

    if total == 0:
        return AnalyticsResponse(
            total_scans=0, distribution={}, mean_confidence=0,
            low_confidence_share=0, per_class=[],
        )

    # distribution of predicted conditions
    counts = Counter(s.predicted_class for s in scans)
    distribution = {
        CLASS_DISPLAY.get(c, c): round(n / total, 3) for c, n in counts.most_common()
    }

    # confidence stats
    confidences = [s.confidence for s in scans]
    mean_conf = round(sum(confidences) / total, 3)
    low_share = round(sum(1 for c in confidences if c < 0.5) / total, 3)

    # per-class average confidence
    per_class = []
    for cls, n in counts.most_common():
        cls_confs = [s.confidence for s in scans if s.predicted_class == cls]
        per_class.append(PerClassStat(
            condition=CLASS_DISPLAY.get(cls, cls),
            count=n,
            avg_confidence=round(sum(cls_confs) / len(cls_confs), 3),
        ))

    return AnalyticsResponse(
        total_scans=total,
        distribution=distribution,
        mean_confidence=mean_conf,
        low_confidence_share=low_share,
        per_class=per_class,
    )
