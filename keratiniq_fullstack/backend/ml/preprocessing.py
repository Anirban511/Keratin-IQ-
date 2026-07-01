"""
Step 2 — OpenCV preprocessing & feature extraction
Extracts hair structural features from microscopy images:
  - Hair strand segmentation
  - Thickness measurement
  - Cuticle integrity (surface texture)
  - Breakage / discontinuity detection
  - Composite keratin health score (0–100)

All functions return deterministic, interpretable numeric features
that are concatenated with CNN features in the hybrid ML pipeline.
"""

import cv2
import numpy as np
from pathlib import Path
from typing import Dict, Optional, Tuple
from PIL import Image


# ── constants ────────────────────────────────────────────────────────────────

TARGET_SIZE   = (512, 512)   # internal processing resolution
GABOR_KSIZE   = 15           # kernel size for cuticle texture analysis
LBP_RADIUS    = 3
LBP_N_POINTS  = 8 * LBP_RADIUS


# ── 1. image loading & normalization ─────────────────────────────────────────

def load_and_normalize(image_input) -> np.ndarray:
    """
    Accepts: file path (str/Path), PIL Image, or numpy array.
    Returns: uint8 BGR numpy array at TARGET_SIZE.

    Applies CLAHE to normalize illumination variations between
    images captured under different microscope settings.
    """
    if isinstance(image_input, (str, Path)):
        img = cv2.imread(str(image_input))
        if img is None:
            raise FileNotFoundError(f"Cannot read image: {image_input}")
    elif isinstance(image_input, Image.Image):
        img = cv2.cvtColor(np.array(image_input), cv2.COLOR_RGB2BGR)
    else:
        img = image_input.copy()

    img = cv2.resize(img, TARGET_SIZE)

    # CLAHE on L channel of LAB to fix uneven illumination
    lab   = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    lab[:, :, 0] = clahe.apply(lab[:, :, 0])
    img = cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)

    return img


# ── 2. strand segmentation ────────────────────────────────────────────────────

def segment_hair(img_bgr: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """
    Segments hair strands from the background using adaptive thresholding
    and morphological cleaning.

    Returns:
        mask      : binary mask (255 = hair strand, 0 = background)
        skeleton  : thinned skeleton of the mask for length/continuity analysis
    """
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)

    # Adaptive threshold handles varying background brightness
    thresh = cv2.adaptiveThreshold(
        gray, 255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY_INV,
        blockSize=21, C=4
    )

    # Morphological cleanup
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    mask   = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, kernel, iterations=2)
    mask   = cv2.morphologyEx(mask,   cv2.MORPH_OPEN,  kernel, iterations=1)

    # Remove very small noise blobs (< 0.1% of image area)
    min_area = TARGET_SIZE[0] * TARGET_SIZE[1] * 0.001
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    clean_mask  = np.zeros_like(mask)
    for cnt in contours:
        if cv2.contourArea(cnt) >= min_area:
            cv2.drawContours(clean_mask, [cnt], -1, 255, -1)

    # Skeletonize for structural analysis
    skeleton = _skeletonize(clean_mask)

    return clean_mask, skeleton


def _skeletonize(mask: np.ndarray) -> np.ndarray:
    """Zhang-Suen thinning via OpenCV ximgproc or iterative erosion fallback."""
    try:
        import cv2.ximgproc
        return cv2.ximgproc.thinning(mask)
    except AttributeError:
        # Fallback: iterative erosion until no change
        skel   = np.zeros_like(mask)
        kernel = cv2.getStructuringElement(cv2.MORPH_CROSS, (3, 3))
        temp   = mask.copy()
        while True:
            eroded = cv2.erode(temp, kernel)
            opened = cv2.dilate(eroded, kernel)
            skel   = cv2.bitwise_or(skel, cv2.subtract(temp, opened))
            temp   = eroded.copy()
            if cv2.countNonZero(temp) == 0:
                break
        return skel


# ── 3. thickness measurement ──────────────────────────────────────────────────

def measure_thickness(mask: np.ndarray, skeleton: np.ndarray) -> Dict[str, float]:
    """
    Estimates strand thickness using the distance transform evaluated at
    skeleton pixels. Diameter ≈ 2 × distance-transform value at centerline.

    Returns dict with mean, std, min, max thickness in pixels.
    A normalized score (0–1) is also returned where 1 = healthy thick strand.
    """
    dist = cv2.distanceTransform(mask, cv2.DIST_L2, 5)
    skel_pixels = np.where(skeleton > 0)

    if len(skel_pixels[0]) == 0:
        return {
            "thickness_mean": 0.0, "thickness_std": 0.0,
            "thickness_min":  0.0, "thickness_max": 0.0,
            "thickness_score": 0.0,
        }

    diameters = dist[skel_pixels] * 2.0  # radius → diameter

    # Calibration: healthy human hair ≈ 60–90 µm; at 512px ≈ 8–15px diameter
    # Score: clamp to [4, 20] px range, normalize
    mean_d = float(diameters.mean())
    score  = float(np.clip((mean_d - 4) / (20 - 4), 0.0, 1.0))

    return {
        "thickness_mean":  round(mean_d, 3),
        "thickness_std":   round(float(diameters.std()), 3),
        "thickness_min":   round(float(diameters.min()), 3),
        "thickness_max":   round(float(diameters.max()), 3),
        "thickness_score": round(score, 4),
    }


# ── 4. cuticle integrity ──────────────────────────────────────────────────────

def measure_cuticle_integrity(img_bgr: np.ndarray, mask: np.ndarray) -> Dict[str, float]:
    """
    Estimates cuticle surface regularity using Gabor filter responses.

    Healthy cuticles show regular, parallel scale patterns.
    Damaged cuticles show irregular, high-variance texture.

    A high cuticle_regularity_score (→1) means healthy surface.
    A low score (→0) means lifted/broken cuticles.
    """
    gray     = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    hair_px  = gray[mask > 0]

    if len(hair_px) < 100:
        return {
            "cuticle_regularity_score": 0.0,
            "texture_energy":           0.0,
            "texture_entropy":          0.0,
        }

    # Gabor responses across 4 orientations
    gabor_energies = []
    for theta in [0, np.pi/4, np.pi/2, 3*np.pi/4]:
        kern = cv2.getGaborKernel(
            (GABOR_KSIZE, GABOR_KSIZE),
            sigma=4.0, theta=theta,
            lambd=10.0, gamma=0.5, psi=0
        )
        filtered = cv2.filter2D(gray, cv2.CV_64F, kern)
        gabor_energies.append(np.mean(filtered[mask > 0] ** 2))

    energy = float(np.mean(gabor_energies))

    # Local Binary Pattern entropy as texture irregularity measure
    lbp     = _compute_lbp(gray, mask)
    entropy = _lbp_entropy(lbp)

    # Regularity: high energy + low entropy → healthy
    # Normalize: clamp entropy to [0, 4] bits range
    reg_score = float(np.clip(
        0.5 * (energy / (energy + 1e-6)) + 0.5 * (1 - entropy / 4.0),
        0.0, 1.0
    ))

    return {
        "cuticle_regularity_score": round(reg_score, 4),
        "texture_energy":           round(energy, 4),
        "texture_entropy":          round(entropy, 4),
    }


def _compute_lbp(gray: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Uniform LBP without skimage dependency."""
    rows, cols = gray.shape
    lbp        = np.zeros_like(gray, dtype=np.uint8)
    for r in range(1, rows - 1):
        for c in range(1, cols - 1):
            center  = gray[r, c]
            pattern = 0
            neighbors = [
                gray[r-1, c-1], gray[r-1, c], gray[r-1, c+1],
                gray[r,   c+1],
                gray[r+1, c+1], gray[r+1, c], gray[r+1, c-1],
                gray[r,   c-1],
            ]
            for i, n in enumerate(neighbors):
                if n >= center:
                    pattern |= (1 << i)
            lbp[r, c] = pattern
    return lbp[mask > 0]


def _lbp_entropy(lbp_values: np.ndarray) -> float:
    hist, _ = np.histogram(lbp_values, bins=256, range=(0, 256))
    hist    = hist[hist > 0].astype(float)
    prob    = hist / hist.sum()
    return float(-np.sum(prob * np.log2(prob)))


# ── 5. breakage / discontinuity detection ─────────────────────────────────────

def detect_breakage(mask: np.ndarray, skeleton: np.ndarray) -> Dict[str, float]:
    """
    Detects strand breakage by analyzing skeleton continuity and
    measuring strand endpoint density.

    High endpoint density → many broken strand tips → high breakage.
    Returns a breakage_score (0 = no breakage, 1 = severe breakage).
    """
    # Endpoint detection: skeleton pixels with exactly 1 neighbor
    endpoints = _find_skeleton_endpoints(skeleton)
    n_endpoints   = int(np.sum(endpoints))

    # Count distinct strands (connected components of skeleton)
    n_labels, labels = cv2.connectedComponents(skeleton)
    n_strands = n_labels - 1  # subtract background

    if n_strands == 0:
        return {
            "breakage_score":      0.0,
            "n_endpoints":         0,
            "n_strands":           0,
            "endpoints_per_strand": 0.0,
        }

    eps_per_strand = n_endpoints / max(n_strands, 1)

    # A continuous healthy strand has exactly 2 endpoints.
    # More than 4 endpoints per strand → broken.
    breakage_score = float(np.clip((eps_per_strand - 2) / 10.0, 0.0, 1.0))

    return {
        "breakage_score":       round(breakage_score, 4),
        "n_endpoints":          n_endpoints,
        "n_strands":            n_strands,
        "endpoints_per_strand": round(eps_per_strand, 3),
    }


def _find_skeleton_endpoints(skeleton: np.ndarray) -> np.ndarray:
    """Returns binary map of skeleton endpoints (degree-1 pixels)."""
    kernel = np.ones((3, 3), dtype=np.float32)
    skel_bin = (skeleton > 0).astype(np.float32)
    # CV_32F is universally supported by filter2D (CV_32S is not on all builds)
    neighbor_count = cv2.filter2D(skel_bin, cv2.CV_32F, kernel) - skel_bin
    return (skeleton > 0) & (np.round(neighbor_count).astype(np.int32) == 1)


# ── 6. composite keratin health score ─────────────────────────────────────────

def compute_keratin_score(features: Dict[str, float]) -> Dict[str, float]:
    """
    Produces a composite Keratin Health Score (0–100) from the extracted
    structural features, with a breakdown by component.

    Weights are derived from literature on keratin structural correlates:
      - Thickness     30%  (KRT31-38 cortex density)
      - Cuticle       40%  (KRT1/5 surface integrity, disulfide bonds)
      - Breakage      30%  (KRT mechanical failure)

    Returns the composite score and component sub-scores.
    """
    thickness_score  = float(features.get("thickness_score", 0))
    cuticle_score    = float(features.get("cuticle_regularity_score", 0))
    breakage_raw     = float(features.get("breakage_score", 0))
    breakage_score   = 1.0 - breakage_raw  # invert: 0 breakage → 1 (good)

    composite = (
        0.30 * thickness_score +
        0.40 * cuticle_score   +
        0.30 * breakage_score
    ) * 100

    return {
        "keratin_score":          round(float(composite), 2),
        "thickness_component":    round(thickness_score * 100, 2),
        "cuticle_component":      round(cuticle_score * 100, 2),
        "breakage_component":     round(breakage_score * 100, 2),
    }


# ── 7. master extraction function ─────────────────────────────────────────────

def extract_all_features(image_input) -> Dict[str, float]:
    """
    Full pipeline: load → normalize → segment → extract → score.

    Args:
        image_input: file path, PIL Image, or numpy BGR array

    Returns:
        Flat dict of all numeric features + keratin score.
        Ready to concatenate with CNN feature vector.
    """
    img               = load_and_normalize(image_input)
    mask, skeleton    = segment_hair(img)

    thickness_feats   = measure_thickness(mask, skeleton)
    cuticle_feats     = measure_cuticle_integrity(img, mask)
    breakage_feats    = detect_breakage(mask, skeleton)

    all_feats = {**thickness_feats, **cuticle_feats, **breakage_feats}
    keratin   = compute_keratin_score(all_feats)
    all_feats.update(keratin)

    # Coverage: fraction of image occupied by hair
    all_feats["hair_coverage"] = round(
        float(np.sum(mask > 0)) / (mask.shape[0] * mask.shape[1]), 4
    )

    return all_feats


def get_feature_vector(features: Dict[str, float]) -> np.ndarray:
    """
    Extracts ordered feature vector for ML models.
    Order must remain consistent across train and inference.
    """
    ORDERED_KEYS = [
        "thickness_mean", "thickness_std", "thickness_min", "thickness_max",
        "thickness_score",
        "cuticle_regularity_score", "texture_energy", "texture_entropy",
        "breakage_score", "n_endpoints", "n_strands", "endpoints_per_strand",
        "keratin_score", "thickness_component", "cuticle_component",
        "breakage_component", "hair_coverage",
    ]
    return np.array([features.get(k, 0.0) for k in ORDERED_KEYS], dtype=np.float32)


FEATURE_DIM = 17  # len(ORDERED_KEYS) above


# ── 8. visualization helper ───────────────────────────────────────────────────

def draw_analysis_overlay(img_bgr: np.ndarray, mask: np.ndarray,
                           skeleton: np.ndarray, features: Dict) -> np.ndarray:
    """
    Returns an annotated BGR image for display in the Streamlit dashboard.
    Overlays: segmentation mask (green), skeleton (yellow), breakage endpoints (red).
    """
    vis = img_bgr.copy()

    # Green tint on mask
    green_layer = np.zeros_like(vis)
    green_layer[mask > 0] = (0, 200, 0)
    vis = cv2.addWeighted(vis, 0.8, green_layer, 0.2, 0)

    # Yellow skeleton
    vis[skeleton > 0] = (0, 255, 255)

    # Red endpoints
    endpoints = _find_skeleton_endpoints(skeleton)
    vis[endpoints] = (0, 0, 255)

    # Score overlay
    score = features.get("keratin_score", 0)
    cv2.putText(
        vis, f"Keratin Score: {score:.1f}/100",
        (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2
    )
    return vis


# ── quick test ────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import sys
    path = sys.argv[1] if len(sys.argv) > 1 else None
    if path:
        feats = extract_all_features(path)
        for k, v in feats.items():
            print(f"  {k:<30} {v}")
    else:
        print("Usage: python preprocessing.py <image_path>")
