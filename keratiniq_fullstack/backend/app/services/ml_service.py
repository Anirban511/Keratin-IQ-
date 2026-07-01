"""
app/services/ml_service.py
ML inference service -- three-tier design.

THE KEY ARCHITECTURE DECISION (explain this in an interview)
------------------------------------------------------------
The ML system has TWO independent halves:
  1. OpenCV structural analysis -> keratin score (thickness/cuticle/breakage).
     Light deps (cv2, numpy, PIL). No model files. Fast.
  2. CNN + XGBoost condition classification.
     Heavy deps (torch, timm, xgboost). Needs trained weights. Slow, GPU-friendly.

Because these are independent, the service supports THREE modes via two env flags
(USE_STRUCTURAL, USE_REAL_MODEL), degrading gracefully:

  Mode        Condition     Keratin score      Deps needed
  stub        hash-based    hash-based         none (deploys anywhere)
  structural  hash-based    REAL (OpenCV)      cv2, numpy, PIL
  full        REAL (CNN)    REAL (OpenCV)      + torch, timm, xgboost

WHY THIS IS THE RIGHT DESIGN:
  - The keratin score is the cheapest, most interpretable signal. We can serve it
    for REAL (mode: structural) on a tiny box without the 800MB model -- so the app
    delivers genuine ML value even before/without the heavy classifier.
  - The single predict() interface never changes; callers don't know which tier ran.
    Swapping tiers is one env var. This is the Strategy pattern + graceful
    degradation -- exactly how you ship ML on constrained infra.
"""

import io
import hashlib
from typing import Dict
from functools import lru_cache

from app.core.config import settings


CLASS_NAMES = [
    "alopecia_areata", "contact_dermatitis", "folliculitis", "head_lice",
    "lichen_planus", "male_pattern_baldness", "psoriasis",
    "seborrheic_dermatitis", "telogen_effluvium", "tinea_capitis",
]
CLASS_DISPLAY = {
    "alopecia_areata": "Alopecia Areata", "contact_dermatitis": "Contact Dermatitis",
    "folliculitis": "Folliculitis", "head_lice": "Head Lice",
    "lichen_planus": "Lichen Planus", "male_pattern_baldness": "Male Pattern Baldness",
    "psoriasis": "Psoriasis", "seborrheic_dermatitis": "Seborrheic Dermatitis",
    "telogen_effluvium": "Telogen Effluvium", "tinea_capitis": "Tinea Capitis (Scalp Ringworm)",
}
RISK_MAP = {
    "alopecia_areata": "high", "contact_dermatitis": "medium", "folliculitis": "medium",
    "head_lice": "low", "lichen_planus": "high", "male_pattern_baldness": "high",
    "psoriasis": "medium", "seborrheic_dermatitis": "medium",
    "telogen_effluvium": "high", "tinea_capitis": "high",
}
REQUIRES_DERM = {"alopecia_areata", "lichen_planus", "tinea_capitis", "head_lice"}


class MLService:
    """Single inference boundary. predict() returns a normalized dict regardless
    of which tier actually ran."""

    def __init__(self):
        self._use_structural = settings.USE_STRUCTURAL
        self._use_real = settings.USE_REAL_MODEL
        if self._use_real:           # full mode implies real keratin score too
            self._use_structural = True

    # -- public API ------------------------------------------------------------

    def predict(self, image_bytes: bytes) -> Dict:
        if self._use_real:
            cls, conf, probs = self._classify_real(image_bytes)
        else:
            cls, conf, probs = self._classify_stub(image_bytes)

        if self._use_structural:
            keratin = self._keratin_structural(image_bytes)
        else:
            keratin = self._keratin_stub(image_bytes)

        return {
            "predicted_class": cls,
            "predicted_display": CLASS_DISPLAY.get(cls, cls),
            "confidence": round(float(conf), 4),
            "risk": RISK_MAP.get(cls, "medium"),
            "probabilities": probs,
            "needs_dermatologist": cls in REQUIRES_DERM,
            "keratin": keratin,
        }

    @property
    def mode(self) -> str:
        if self._use_real:
            return "full"
        if self._use_structural:
            return "structural"
        return "stub"

    # -- condition classification ----------------------------------------------

    def _classify_stub(self, image_bytes: bytes):
        h = hashlib.sha256(image_bytes).hexdigest()
        idx = int(h[:8], 16) % len(CLASS_NAMES)
        cls = CLASS_NAMES[idx]
        base = (int(h[8:10], 16) % 25) / 100
        top = round(0.70 + base, 4)
        probs = {c: round((1 - top) / (len(CLASS_NAMES) - 1), 4) for c in CLASS_NAMES}
        probs[cls] = top
        return cls, top, probs

    def _classify_real(self, image_bytes: bytes):
        model = self._load_real_model()
        from PIL import Image
        img = Image.open(io.BytesIO(image_bytes)).convert("RGB")
        from ml.preprocessing import extract_all_features, get_feature_vector
        from ml.cnn_extractor import extract_cnn_features_single
        from ml.dataset import get_transforms
        ocv_vec = get_feature_vector(extract_all_features(img))
        cnn_vec = extract_cnn_features_single(model["cnn"], get_transforms("val")(img))
        pred = model["predictor"].predict(cnn_vec, ocv_vec)
        return pred["health_class"], pred["confidence"], pred["health_probs"]

    @lru_cache(maxsize=1)
    def _load_real_model(self):
        from ml.cnn_extractor import load_cnn_model
        from ml.hybrid_classifier import HybridPredictor
        return {
            "cnn": load_cnn_model(f"{settings.MODEL_DIR}/cnn_best.pth"),
            "predictor": HybridPredictor.load(settings.MODEL_DIR),
        }

    # -- keratin structural breakdown ------------------------------------------

    def _keratin_structural(self, image_bytes: bytes) -> Dict:
        """REAL keratin score via the OpenCV pipeline (no CNN needed)."""
        try:
            from PIL import Image
            from ml.preprocessing import extract_all_features
            img = Image.open(io.BytesIO(image_bytes)).convert("RGB")
            f = extract_all_features(img)
            return {
                "score": round(float(f.get("keratin_score", 0)), 1),
                "thickness": round(float(f.get("thickness_component", 0)), 1),
                "cuticle": round(float(f.get("cuticle_component", 0)), 1),
                "breakage": round(float(f.get("breakage_component", 0)), 1),
                "source": "opencv",
            }
        except Exception:
            return self._keratin_stub(image_bytes)

    def _keratin_stub(self, image_bytes: bytes) -> Dict:
        h = hashlib.sha256(image_bytes).hexdigest()
        thickness = 30 + (int(h[10:12], 16) % 60)
        cuticle = 30 + (int(h[12:14], 16) % 60)
        breakage = 30 + (int(h[14:16], 16) % 60)
        score = round(0.30 * thickness + 0.40 * cuticle + 0.30 * breakage, 1)
        return {
            "score": score, "thickness": float(thickness),
            "cuticle": float(cuticle), "breakage": float(breakage), "source": "stub",
        }


ml_service = MLService()
