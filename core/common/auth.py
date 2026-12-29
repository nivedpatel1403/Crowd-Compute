from __future__ import annotations

import hmac
import os
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, Optional

import jwt
from fastapi import Header, HTTPException, status

DEFAULT_DEV_API_KEY = "crowdcompute-dev-api-key"
DEFAULT_DEV_JWT_SECRET = "crowdcompute-dev-jwt-secret"


def get_api_key() -> str:
    return os.environ.get("CROWDCOMPUTE_API_KEY", DEFAULT_DEV_API_KEY)


def get_jwt_secret() -> str:
    return os.environ.get("CROWDCOMPUTE_JWT_SECRET", DEFAULT_DEV_JWT_SECRET)


def get_jwt_algorithm() -> str:
    return "HS256"


def verify_cluster_api_key(
    x_api_key: Optional[str] = Header(default=None, alias="X-API-Key"),
    authorization: Optional[str] = Header(default=None, alias="Authorization"),
) -> str:
    """Validate the shared cluster API key on worker registration."""
    candidate = x_api_key
    if not candidate and authorization and authorization.lower().startswith("bearer "):
        candidate = authorization[7:].strip()

    expected = get_api_key()
    if not candidate or not hmac.compare_digest(candidate, expected):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or missing cluster API key",
        )
    return candidate


def issue_worker_jwt(worker_id: str, expires_hours: Optional[int] = None) -> str:
    """Issue a signed HS256 JWT bound to worker_id."""
    ttl_hours = expires_hours or int(os.environ.get("CROWDCOMPUTE_JWT_EXPIRE_HOURS", "24"))
    now = datetime.now(timezone.utc)
    payload = {
        "sub": worker_id,
        "role": "worker",
        "iat": int(now.timestamp()),
        "exp": int((now + timedelta(hours=ttl_hours)).timestamp()),
    }
    return jwt.encode(payload, get_jwt_secret(), algorithm=get_jwt_algorithm())


def decode_worker_jwt(token: str) -> Dict[str, Any]:
    """Decode and validate a worker JWT."""
    try:
        claims = jwt.decode(
            token,
            get_jwt_secret(),
            algorithms=[get_jwt_algorithm()],
        )
    except jwt.PyJWTError as exc:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail=f"Invalid or expired worker token: {exc}",
        ) from exc

    if claims.get("role") != "worker" or not claims.get("sub"):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Token missing required worker claims",
        )
    return claims


def require_worker_jwt(
    authorization: Optional[str] = Header(default=None, alias="Authorization"),
) -> Dict[str, Any]:
    """FastAPI dependency requiring a valid worker Bearer JWT."""
    if not authorization or not authorization.lower().startswith("bearer "):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Missing Bearer worker token",
        )
    token = authorization[7:].strip()
    return decode_worker_jwt(token)


def assert_worker_identity(claims: Dict[str, Any], worker_id: str) -> None:
    """Ensure the authenticated JWT subject matches the requested worker_id."""
    if claims.get("sub") != worker_id:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Worker token subject does not match worker_id",
        )
