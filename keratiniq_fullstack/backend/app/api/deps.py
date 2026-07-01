"""
app/api/deps.py
Shared route dependencies.

get_current_user is the auth gate: it reads the Bearer token, verifies it,
loads the user, and injects it into protected routes. Any route that needs
auth simply declares `user: User = Depends(get_current_user)` and FastAPI
handles the 401 automatically if the token is missing/invalid.
"""

from fastapi import Depends, HTTPException, status
from fastapi.security import HTTPBearer, HTTPAuthorizationCredentials
from sqlalchemy.orm import Session

from app.core.database import get_db
from app.core.security import decode_access_token
from app.models.user import User


bearer_scheme = HTTPBearer(auto_error=False)


def get_current_user(
    creds: HTTPAuthorizationCredentials = Depends(bearer_scheme),
    db: Session = Depends(get_db),
) -> User:
    """Resolve the authenticated user from the Authorization: Bearer header."""
    cred_exc = HTTPException(
        status_code=status.HTTP_401_UNAUTHORIZED,
        detail="Not authenticated",
        headers={"WWW-Authenticate": "Bearer"},
    )
    if creds is None:
        raise cred_exc

    user_id = decode_access_token(creds.credentials)
    if user_id is None:
        raise cred_exc

    user = db.query(User).filter(User.id == user_id).first()
    if user is None or not user.is_active:
        raise cred_exc
    return user
