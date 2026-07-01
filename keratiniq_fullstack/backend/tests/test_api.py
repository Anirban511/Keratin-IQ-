"""
tests/test_api.py
Integration tests for the API using FastAPI's TestClient.

Covers the full happy path: register -> login -> analyze -> history ->
analytics, plus auth failures and validation. Run with: pytest

These run entirely in STUB mode (no torch, no model files), so CI stays fast.
"""

import io
import os
import pytest
from fastapi.testclient import TestClient

# use an isolated test DB
os.environ["DATABASE_URL"] = "sqlite:///./test_keratiniq.db"
os.environ["USE_REAL_MODEL"] = "False"

from app.main import app  # noqa: E402
from app.core.database import init_db  # noqa: E402

# create tables for the test DB (startup event doesn't fire with TestClient)
init_db()

client = TestClient(app)


def _fake_png() -> bytes:
    """Minimal valid PNG bytes for upload tests."""
    # 1x1 transparent PNG
    import base64
    b64 = ("iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNk"
           "+M9QDwADhgGAWjR9awAAAABJRU5ErkJggg==")
    return base64.b64decode(b64)


@pytest.fixture(scope="module")
def auth_token():
    """Register a user and return their token."""
    email = "test@example.com"
    client.post("/api/auth/register", json={
        "email": email, "password": "secret123", "full_name": "Test User",
    })
    resp = client.post("/api/auth/login", json={"email": email, "password": "secret123"})
    return resp.json()["access_token"]


def test_health():
    resp = client.get("/health")
    assert resp.status_code == 200
    assert resp.json()["status"] == "ok"


def test_register_duplicate_email():
    client.post("/api/auth/register", json={"email": "dup@example.com", "password": "secret123"})
    resp = client.post("/api/auth/register", json={"email": "dup@example.com", "password": "secret123"})
    assert resp.status_code == 409


def test_login_wrong_password():
    client.post("/api/auth/register", json={"email": "wp@example.com", "password": "secret123"})
    resp = client.post("/api/auth/login", json={"email": "wp@example.com", "password": "wrong"})
    assert resp.status_code == 401


def test_analyze_requires_auth():
    resp = client.post("/api/scans/analyze", files={"file": ("h.png", _fake_png(), "image/png")})
    assert resp.status_code == 401


def test_analyze_happy_path(auth_token):
    headers = {"Authorization": f"Bearer {auth_token}"}
    resp = client.post("/api/scans/analyze",
                       files={"file": ("hair.png", _fake_png(), "image/png")},
                       headers=headers)
    assert resp.status_code == 201
    data = resp.json()
    assert "predicted_class" in data
    assert "recommendation" in data
    assert 0 <= data["confidence"] <= 1


def test_analyze_deterministic(auth_token):
    """Same image -> same prediction (stub mode is deterministic)."""
    headers = {"Authorization": f"Bearer {auth_token}"}
    img = _fake_png()
    r1 = client.post("/api/scans/analyze", files={"file": ("a.png", img, "image/png")}, headers=headers)
    r2 = client.post("/api/scans/analyze", files={"file": ("a.png", img, "image/png")}, headers=headers)
    assert r1.json()["predicted_class"] == r2.json()["predicted_class"]


def test_reject_bad_filetype(auth_token):
    headers = {"Authorization": f"Bearer {auth_token}"}
    resp = client.post("/api/scans/analyze",
                       files={"file": ("doc.txt", b"hello", "text/plain")},
                       headers=headers)
    assert resp.status_code == 415


def test_history_and_analytics(auth_token):
    headers = {"Authorization": f"Bearer {auth_token}"}
    # ensure at least one scan exists
    client.post("/api/scans/analyze", files={"file": ("h.png", _fake_png(), "image/png")}, headers=headers)

    hist = client.get("/api/scans", headers=headers)
    assert hist.status_code == 200
    assert isinstance(hist.json(), list)

    stats = client.get("/api/analytics", headers=headers)
    assert stats.status_code == 200
    assert stats.json()["total_scans"] >= 1


def test_analyze_returns_keratin_breakdown(auth_token):
    """Every scan returns a keratin score with thickness/cuticle/breakage parts."""
    headers = {"Authorization": f"Bearer {auth_token}"}
    resp = client.post("/api/scans/analyze",
                       files={"file": ("hair.png", _fake_png(), "image/png")},
                       headers=headers)
    assert resp.status_code == 201
    k = resp.json()["keratin"]
    assert k is not None
    for field in ["score", "thickness", "cuticle", "breakage", "source"]:
        assert field in k
    # in stub mode the source is "stub"; with cv2 + USE_STRUCTURAL it's "opencv"
    assert k["source"] in ("stub", "opencv")


def teardown_module(module):
    """Clean up the test DB."""
    for f in ["test_keratiniq.db"]:
        if os.path.exists(f):
            os.remove(f)
