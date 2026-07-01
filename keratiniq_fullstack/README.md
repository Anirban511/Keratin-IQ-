# KeratinIQ — Full-Stack Hair Diagnostics Platform

A full-stack web application that classifies hair/scalp conditions from an image,
predicts hairfall risk, and recommends a personalized product routine.

This is the **SDE / full-stack** version of the project: a decoupled frontend +
backend architecture with authentication, a database, a REST API, and cloud
deployment — built around the ML model rather than being just an ML script.

---

## Architecture

```
┌──────────────────────┐       ┌───────────────────────────┐       ┌──────────────────┐
│  Next.js + TS + TW   │       │  FastAPI backend          │       │  Postgres / SQLite│
│  (Vercel)            │──────▶│  (Render / Railway)       │──────▶│  (Supabase/Render)│
│                      │ HTTPS │                           │  SQL  │                  │
│  • landing/login     │  JWT  │  • JWT auth (bcrypt)      │       │  • users          │
│  • analyze (upload)  │       │  • REST API               │       │  • scans          │
│  • history           │       │  • ML service (stub/real) │       │                  │
│  • analytics charts  │       │  • rate limit, CORS       │       │                  │
└──────────────────────┘       └───────────────────────────┘       └──────────────────┘
   what users see                 where logic + model run             where data lives
```

**Why split it this way?** Vercel's serverless functions cap at ~250 MB and have
no GPU, so a PyTorch + OpenCV model (800 MB+) physically cannot run there. The
production-correct answer is to decouple: a lightweight frontend on Vercel calling
a dedicated inference backend on a host that allows large containers. This is how
real ML products are structured, and the split is the key SDE talking point.

---

## Tech Stack

| Layer | Tech |
|-------|------|
| Frontend | Next.js 14 (App Router), TypeScript, Tailwind CSS, Recharts |
| Backend | FastAPI, SQLAlchemy, Pydantic, python-jose (JWT), passlib (bcrypt) |
| Database | SQLite (local) / Postgres (production) |
| ML (optional) | PyTorch, timm (EfficientNet), OpenCV, XGBoost |
| Deploy | Vercel (frontend), Render (backend), Supabase or Render Postgres (database), Docker |

---

## Project Structure

```
keratiniq_fullstack/
├── backend/
│   ├── app/
│   │   ├── main.py               # FastAPI app: CORS, rate limit, routers, lifespan
│   │   ├── core/                 # config, database, security (JWT + bcrypt)
│   │   ├── models/               # SQLAlchemy models (User, Scan)
│   │   ├── schemas/              # Pydantic request/response schemas
│   │   ├── services/             # ml_service (stub/real), recommendation_service
│   │   └── api/                  # auth, scans, analytics routes + deps
│   ├── ml/                       # the model pipeline (only used in real mode)
│   ├── tests/                    # pytest API tests (run in stub mode)
│   ├── Dockerfile
│   ├── requirements.txt          # lightweight (stub mode)
│   └── requirements-ml.txt       # heavy ML deps (real mode only)
├── render.yaml                   # Render blueprint (API + Postgres)
├── render-supabase.yaml          # Render blueprint (API + Supabase DB)
├── supabase/                     # Supabase migrations + CLI config
├── DEPLOY.md                     # step-by-step hosting guide
└── frontend/
    ├── src/
    │   ├── app/                  # pages: /, /login, /analyze, /history, /analytics
    │   ├── components/           # Navbar
    │   └── lib/                  # api client (typed), auth context
    ├── package.json
    └── vercel.json
```

---

## Run Locally

### 1. Backend

```bash
cd backend
python -m venv venv && source venv/bin/activate   # (Windows: venv\Scripts\activate)
pip install -r requirements.txt
cp .env.example .env                                # defaults work out of the box
uvicorn app.main:app --reload
```

Backend runs at `http://localhost:8000`. Interactive API docs at `http://localhost:8000/docs`.

It starts in **stub mode** — predictions are deterministic fakes derived from the
image, so you can build and test the entire app without the ML model or torch.

### 2. Frontend

```bash
cd frontend
npm install
cp .env.local.example .env.local                   # points at localhost:8000
npm run dev
```

Frontend runs at `http://localhost:3000`.

### 3. Try it

Register an account → upload any image on the Analyze page → see the diagnosis,
recommendation, and (after a few scans) the Analytics charts.

---

## Run the Tests

```bash
cd backend
pytest -q
```

Covers register/login, auth failures, the analyze happy path, deterministic
predictions, file-type validation, history, and analytics. All run in stub mode.

---

## Enabling Real ML

The backend has **three inference tiers**, selected by two env flags. This lets
you serve real ML value without forcing the full 800 MB stack onto every deploy.

| Mode | Condition | Keratin score | Set | Deps |
|------|-----------|---------------|-----|------|
| `stub` | faked | faked | (default) | none |
| `structural` | faked | **real (OpenCV)** | `USE_STRUCTURAL=true` | `requirements-structural.txt` |
| `full` | **real (CNN)** | **real (OpenCV)** | `USE_REAL_MODEL=true` | `requirements-ml.txt` + weights |

```bash
# structural mode — real keratin score, light deps, no model files
pip install -r requirements.txt -r requirements-structural.txt
export USE_STRUCTURAL=true
uvicorn app.main:app --reload

# full mode — real CNN classifier too (needs trained weights in ml/models/)
pip install -r requirements.txt -r requirements-ml.txt
export USE_REAL_MODEL=true
uvicorn app.main:app --reload
```

The keratin score is OpenCV-only and independent of the CNN, so `structural` mode
delivers a genuine, interpretable measurement on tiny infrastructure. See
`backend/ML_INTEGRATION.md` for the full design rationale.

---

## Deployment

Full step-by-step instructions: **[DEPLOY.md](./DEPLOY.md)**

Quick overview:

| Layer | Platform | Config file |
|-------|----------|-------------|
| Frontend | **Vercel** | `frontend/vercel.json`, root dir = `frontend/` |
| Backend API | **Render** | `render.yaml` or `render-supabase.yaml` |
| Database | **Supabase** (recommended) or Render Postgres | `supabase/migrations/` |

### Order of operations

1. **Database** — create a Supabase project (or let `render.yaml` provision Render Postgres).
2. **Backend** — Render → Blueprint → deploy from repo.
3. **Frontend** — Vercel → import repo, root = `frontend/`, set `NEXT_PUBLIC_API_URL`.
4. **CORS** — set `CORS_ORIGINS` on Render to your Vercel URL.

### Backend → Render

- **With Supabase DB:** use `render-supabase.yaml`, set `DATABASE_URL` to your Supabase URI.
- **All-in-one:** use `render.yaml` — provisions API + free Postgres automatically.

### Frontend → Vercel

1. New Project → root directory **`frontend/`**.
2. Env var: `NEXT_PUBLIC_API_URL` = your Render API URL (no trailing slash).
3. Deploy.

### Database → Supabase

1. Create project at [supabase.com](https://supabase.com).
2. Copy **Direct connection** URI from Project Settings → Database.
3. Paste into Render as `DATABASE_URL`.

Tables are created on first API startup; optional SQL migration in `supabase/migrations/`.

---

## API Reference (summary)

| Method | Endpoint | Auth | Purpose |
|--------|----------|------|---------|
| POST | `/api/auth/register` | — | Create account, returns JWT |
| POST | `/api/auth/login` | — | Log in, returns JWT |
| GET | `/api/auth/me` | ✓ | Current user |
| POST | `/api/scans/analyze` | ✓ | Upload image → diagnosis + recommendation |
| GET | `/api/scans` | ✓ | Scan history (paginated) |
| GET | `/api/scans/{id}` | ✓ | One scan |
| GET | `/api/analytics` | ✓ | Descriptive stats over the user's scans |
| GET | `/health` | — | Health check |

Full interactive docs (Swagger) are auto-generated at `/docs`.

---

## What Makes This an SDE Project

- **Decoupled architecture** with a clear frontend/backend boundary and a documented reason for the split.
- **REST API design** — resource-oriented routes, proper status codes (201/401/409/413/415/429), pagination.
- **Authentication** — stateless JWT, bcrypt-hashed passwords, a dependency-injected auth gate.
- **Database** — relational models with a one-to-many relationship, portable across SQLite and Postgres.
- **Service layer** — the ML model sits behind an interface (Strategy pattern) with a stub/real toggle, so the system is testable and deployable without the heavy model.
- **Production concerns** — CORS, rate limiting, health checks, env-based config (12-factor), Docker, and a tested deploy path.
- **Testing** — an integration test suite that runs in CI without GPU or model files.
