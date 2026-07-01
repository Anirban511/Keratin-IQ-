"""
app/api/scans.py
Scan routes: analyze an image, list history, fetch one scan.

POST /scans/analyze is the core endpoint: upload image -> ML inference ->
recommendation -> persist -> return result. All scan routes are protected
(require a valid JWT) and are scoped to the authenticated user.
"""

from fastapi import APIRouter, Depends, UploadFile, File, HTTPException
from sqlalchemy.orm import Session

from app.core.database import get_db
from app.models.user import User
from app.models.scan import Scan
from app.api.deps import get_current_user
from app.services.ml_service import ml_service
from app.services.recommendation_service import recommend
from app.schemas import ScanResult, ScanSummary


router = APIRouter(prefix="/scans", tags=["scans"])

MAX_IMAGE_BYTES = 10 * 1024 * 1024  # 10 MB
ALLOWED_TYPES = {"image/jpeg", "image/png", "image/jpg", "image/webp"}


@router.post("/analyze", response_model=ScanResult, status_code=201)
async def analyze(
    file: UploadFile = File(...),
    user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    """
    Analyze an uploaded hair image:
      1. validate the upload
      2. run ML inference
      3. build a product recommendation
      4. persist the scan
      5. return the full result
    """
    # ── validation ────────────────────────────────────────────────────────────
    if file.content_type not in ALLOWED_TYPES:
        raise HTTPException(status_code=415,
                            detail=f"Unsupported type {file.content_type}. Use JPEG/PNG/WebP.")
    image_bytes = await file.read()
    if len(image_bytes) == 0:
        raise HTTPException(status_code=400, detail="Empty file")
    if len(image_bytes) > MAX_IMAGE_BYTES:
        raise HTTPException(status_code=413, detail="Image too large (max 10 MB)")

    # ── inference + recommendation ────────────────────────────────────────────
    try:
        pred = ml_service.predict(image_bytes)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Inference failed: {e}")

    rec = recommend(pred["predicted_class"], pred["risk"], pred["needs_dermatologist"])

    # ── persist ────────────────────────────────────────────────────────────────
    keratin = pred.get("keratin", {})
    scan = Scan(
        user_id=user.id,
        predicted_class=pred["predicted_class"],
        confidence=pred["confidence"],
        risk=pred["risk"],
        keratin_score=keratin.get("score"),
    )
    scan.probabilities = pred["probabilities"]
    scan.recommendation = rec
    scan.keratin = keratin
    db.add(scan)
    db.commit()
    db.refresh(scan)

    return ScanResult(
        id=scan.id,
        predicted_class=pred["predicted_class"],
        predicted_display=pred["predicted_display"],
        confidence=pred["confidence"],
        risk=pred["risk"],
        keratin_score=keratin.get("score"),
        keratin=keratin or None,
        probabilities=pred["probabilities"],
        needs_dermatologist=pred["needs_dermatologist"],
        recommendation=rec,
        created_at=scan.created_at,
    )


@router.get("", response_model=list[ScanSummary])
def history(
    user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
    limit: int = 20,
    offset: int = 0,
):
    """Return the user's scan history (most recent first), paginated."""
    limit = min(limit, 100)
    scans = (
        db.query(Scan)
        .filter(Scan.user_id == user.id)
        .order_by(Scan.created_at.desc())
        .offset(offset).limit(limit)
        .all()
    )
    from app.services.ml_service import CLASS_DISPLAY
    return [
        ScanSummary(
            id=s.id, predicted_class=s.predicted_class,
            predicted_display=CLASS_DISPLAY.get(s.predicted_class, s.predicted_class),
            confidence=s.confidence, risk=s.risk, created_at=s.created_at,
        ) for s in scans
    ]


@router.get("/{scan_id}", response_model=ScanResult)
def get_scan(
    scan_id: str,
    user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    """Fetch one scan by id (only if it belongs to the user)."""
    scan = db.query(Scan).filter(Scan.id == scan_id, Scan.user_id == user.id).first()
    if not scan:
        raise HTTPException(status_code=404, detail="Scan not found")

    from app.services.ml_service import CLASS_DISPLAY
    return ScanResult(
        id=scan.id, predicted_class=scan.predicted_class,
        predicted_display=CLASS_DISPLAY.get(scan.predicted_class, scan.predicted_class),
        confidence=scan.confidence, risk=scan.risk, keratin_score=scan.keratin_score,
        keratin=scan.keratin or None,
        probabilities=scan.probabilities,
        needs_dermatologist=scan.predicted_class in
            {"alopecia_areata", "lichen_planus", "tinea_capitis", "head_lice"},
        recommendation=scan.recommendation, created_at=scan.created_at,
    )
