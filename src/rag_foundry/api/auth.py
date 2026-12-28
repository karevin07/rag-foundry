"""Optional constant-time API token authentication for write endpoints."""

from __future__ import annotations

import hmac

from fastapi import Header, HTTPException, Request, status


def verify_write_token(
    request: Request,
    authorization: str | None = Header(default=None),
    x_api_token: str | None = Header(default=None, alias="X-API-Token"),
) -> None:
    """Enforce API_TOKEN on write routes when configured in settings."""
    expected_token: str = getattr(request.app.state.settings, "api_token", "")
    if not expected_token:
        return

    provided = ""
    if authorization and authorization.lower().startswith("bearer "):
        provided = authorization[7:].strip()
    elif x_api_token:
        provided = x_api_token.strip()

    if not provided or not hmac.compare_digest(provided, expected_token):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or missing API token for write endpoint.",
            headers={"WWW-Authenticate": "Bearer"},
        )
