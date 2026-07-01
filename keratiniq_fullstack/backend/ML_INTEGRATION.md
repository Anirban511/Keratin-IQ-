# ML Integration — Design Rationale

This document explains **how** the ML system is wired into the full-stack app and
**why** this particular approach is the right engineering choice. It is written so
you can defend every decision in an interview.

---

## The problem this solves

The original ML project was a monolithic script: load PyTorch, load OpenCV, run
everything, print a result. That works on a laptop but cannot be served to users
on real infrastructure, because:

- **PyTorch + timm + OpenCV is ~800 MB+.** It won't fit on Vercel serverless
  (250 MB cap) and is heavy even for a small backend instance.
- **The model needs trained weight files.** You can't deploy or run CI without them.
- **Cold starts are slow.** Loading a CNN on every request is a non-starter.

So the integration question is: *how do you serve ML value without forcing the
entire heavy stack onto every deployment?*

---

## The key insight: the ML system has two independent halves

The pipeline is not one indivisible thing. It is two separable signals:

| Half | What it produces | Dependencies | Cost |
|------|------------------|--------------|------|
| **OpenCV structural analysis** | Keratin score: thickness, cuticle, breakage | `cv2`, `numpy`, `PIL` (~50 MB) | Fast, CPU |
| **CNN + XGBoost classifier** | The condition (1 of 10) + probabilities | `torch`, `timm`, `xgboost` (~800 MB) + weights | Slow, GPU-friendly |

The keratin score does **not** depend on the CNN. It is pure classical image
processing — distance transform for thickness, Gabor filters for cuticle texture,
skeleton-endpoint counting for breakage. This separability is the whole basis of
the design.

---

## The solution: a three-tier inference service

A single `MLService.predict()` method, with three modes selected by two env flags:

```
                USE_STRUCTURAL   USE_REAL_MODEL
  stub          false            false      → both signals faked (hash-based)
  structural    true             false      → REAL keratin score, faked condition
  full          (implied true)   true       → REAL keratin score + REAL condition
```

```python
def predict(self, image_bytes):
    # condition: real CNN if enabled, else deterministic hash stub
    cls, conf, probs = self._classify_real(...) if self._use_real \
                       else self._classify_stub(...)
    # keratin: real OpenCV if enabled, else hash stub
    keratin = self._keratin_structural(...) if self._use_structural \
              else self._keratin_stub(...)
    return {...}   # identical shape regardless of tier
```

**The caller (the API route) never knows or cares which tier ran.** The response
shape is identical. Swapping tiers is one environment variable.

---

## Why this is the right design (the interview answer)

### 1. It is the Strategy pattern + graceful degradation
The inference strategy is swappable behind a stable interface. The system
degrades gracefully: if `cv2` isn't installed, structural mode falls back to the
stub instead of crashing (a `try/except` around the OpenCV call). This is exactly
how production ML services are built on constrained infrastructure.

### 2. It delivers real ML value cheaply
The keratin score is the most **interpretable** signal — you can point at
"cuticle integrity = 20/100" and explain exactly what it measures. Because it's
OpenCV-only, you can serve it **for real** on a tiny box without the 800 MB model.
So the product is genuinely useful in `structural` mode, before you ever deploy
the heavy classifier. You don't have to choose between "deploy everything" and
"deploy nothing."

### 3. It keeps deployment and CI fast
The default deploy (`stub` or `structural`) installs only light dependencies, so
it fits free-tier hosting and the test suite runs in CI without GPU or model
files. The heavy `requirements-ml.txt` is opt-in. This is the difference between
a project that "works on my machine" and one that actually ships.

### 4. It decouples the API contract from the model
The API route, the database, the frontend — none of them know how prediction
happens. If you later swap EfficientNet for a Vision Transformer, or move
inference to a separate microservice, nothing upstream changes. The boundary is
clean.

---

## How the data flows end-to-end

```
POST /scans/analyze  (multipart image, JWT-authenticated)
        │
        ▼
  validate upload (type, size)
        │
        ▼
  MLService.predict(image_bytes)
        │   ├─ condition  → CNN+XGBoost  OR  hash stub
        │   └─ keratin    → OpenCV       OR  hash stub
        ▼
  RecommendationService.recommend(condition, risk)
        │
        ▼
  persist Scan row (prediction + keratin breakdown + recommendation)
        │
        ▼
  return ScanResult  → frontend renders diagnosis + keratin bars + routine
```

The keratin breakdown is stored on every scan, so it also appears in history and
feeds future analytics.

---

## What surfaces in the UI

The Analyze page now shows a **Keratin Structural Analysis** card:

- The composite score (0–100), labelled "OpenCV measured" or "estimated" so the
  user (and an interviewer) can see which tier produced it.
- Three component bars — thickness, cuticle integrity, breakage resistance —
  color-coded green/amber/red by value.
- A note that these come from classical image analysis, independent of the
  condition classifier.

This is honest by construction: the `source` field never lies about whether a
number is a real measurement or a stub.

---

## One real bug this surfaced (worth mentioning)

Wiring in the real OpenCV path exposed a latent bug in the original
`_find_skeleton_endpoints`: it called `cv2.filter2D` with a `uint8` source and a
`CV_32S` destination, which some OpenCV builds reject
(`Unsupported combination of source/destination format`). The fix was to filter in
`CV_32F` (universally supported) and round back to int. This is a good example to
mention — integrating code into a new environment is exactly where such latent
bugs surface, and catching it is part of real engineering.

---

## Summary talking point

> "The ML system has two independent halves — a light OpenCV keratin score and a
> heavy CNN classifier. I put them behind one inference interface with three tiers,
> so the app can serve the real, interpretable keratin score on tiny infrastructure
> without the 800 MB model, and the heavy classifier becomes an opt-in upgrade
> flipped by an env var. The API, database, and frontend never know which tier ran."
