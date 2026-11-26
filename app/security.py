import hmac

from fastapi import Header, HTTPException, status

from app.config import get_settings


def require_internal_key(x_internal_key: str | None = Header(default=None)) -> None:
    """Only the ShikkhaAI backend may call this service (shared secret, constant-time compare)."""
    expected = get_settings().ai_service_key
    if not x_internal_key or not hmac.compare_digest(x_internal_key, expected):
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail={"code": "UNAUTHORIZED"})
