"""
app/core/security.py
Authentication primitives: password hashing (bcrypt) and JWT tokens.

Passwords are never stored in plaintext -- only bcrypt hashes. JWTs are
signed with SECRET_KEY and carry the user id + expiry. This is the standard
stateless-auth pattern: the server doesn't store sessions; the signed token
IS the proof of identity.
"""

from datetime import datetime, timedelta, timezone
from typing import Optional

from jose import JWTError, jwt
from passlib.context import CryptContext

from app.core.config import settings


pwd_context = CryptContext(schemes=["bcrypt"], deprecated="auto")


# ── password hashing ──────────────────────────────────────────────────────────

def hash_password(plain: str) -> str:
    """Hash a plaintext password with bcrypt (includes a random salt)."""
    return pwd_context.hash(plain)


def verify_password(plain: str, hashed: str) -> bool:
    """Check a plaintext password against a stored bcrypt hash."""
    return pwd_context.verify(plain, hashed)


# ── JWT tokens ──────────────────────────────────────────────────────────────

def create_access_token(subject: str, expires_minutes: Optional[int] = None) -> str:
    """
    Create a signed JWT.

    `subject` is the user id (stored in the standard 'sub' claim).
    The token is self-contained: anyone with SECRET_KEY can verify it,
    so no server-side session storage is needed.
    """
    expire = datetime.now(timezone.utc) + timedelta(
        minutes=expires_minutes or settings.ACCESS_TOKEN_EXPIRE_MINUTES
    )
    payload = {"sub": str(subject), "exp": expire}
    return jwt.encode(payload, settings.SECRET_KEY, algorithm=settings.ALGORITHM)


def decode_access_token(token: str) -> Optional[str]:
    """
    Verify a JWT and return the subject (user id), or None if invalid/expired.
    """
    try:
        payload = jwt.decode(token, settings.SECRET_KEY, algorithms=[settings.ALGORITHM])
        return payload.get("sub")
    except JWTError:
        return None
