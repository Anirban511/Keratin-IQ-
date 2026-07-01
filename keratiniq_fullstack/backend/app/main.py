"""
app/main.py
FastAPI application entry point.

Wires together: CORS, a simple rate limiter, exception handling, the routers,
and DB initialization on startup. This is the composition root -- everything
the app needs is assembled here.
"""

import time
from contextlib import asynccontextmanager
from collections import defaultdict, deque

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from app.core.config import settings
from app.core.database import init_db
from app.api import auth, scans, analytics
from app.services.ml_service import ml_service


@asynccontextmanager
async def lifespan(app: FastAPI):
    # startup: create tables
    init_db()
    yield
    # shutdown: nothing to clean up


app = FastAPI(
    title=settings.APP_NAME,
    version=settings.APP_VERSION,
    description="Hair-condition diagnostics & product recommendation API.",
    lifespan=lifespan,
)

# ── CORS: allow the Vercel frontend to call this API ──────────────────────────
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origins_list,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ── simple in-memory rate limiter ─────────────────────────────────────────────
# Sliding-window per client IP. Good enough for a single instance; in a
# multi-instance deploy you'd back this with Redis. Demonstrates the concept.
_request_log: dict[str, deque] = defaultdict(deque)


@app.middleware("http")
async def rate_limit(request: Request, call_next):
    # only rate-limit the expensive analyze endpoint
    if request.url.path.endswith("/scans/analyze"):
        client = request.client.host if request.client else "unknown"
        now = time.time()
        window = _request_log[client]
        # drop timestamps older than 60s
        while window and window[0] < now - 60:
            window.popleft()
        if len(window) >= settings.RATE_LIMIT_PER_MINUTE:
            return JSONResponse(
                status_code=429,
                content={"detail": "Rate limit exceeded. Try again in a minute."},
            )
        window.append(now)
    return await call_next(request)


# ── health check (used by Render/Railway + uptime monitors) ───────────────────
@app.get("/health", tags=["health"])
def health():
    return {"status": "ok", "version": settings.APP_VERSION,
            "model_mode": ml_service.mode}


@app.get("/", tags=["health"])
def root():
    return {"message": f"{settings.APP_NAME} is running", "docs": "/docs"}


# ── routers ───────────────────────────────────────────────────────────────────
app.include_router(auth.router, prefix="/api")
app.include_router(scans.router, prefix="/api")
app.include_router(analytics.router, prefix="/api")
