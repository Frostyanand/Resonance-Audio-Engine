"""Structured error types and FastAPI handlers for `/api/v1`."""

from __future__ import annotations

from typing import Any

from fastapi import Request
from fastapi.responses import JSONResponse


class StudioError(RuntimeError):
    """Typed studio domain error carrying failure stage and retryability."""

    def __init__(
        self,
        message: str,
        *,
        error_code: str = "studio_error",
        stage: str = "control_plane",
        retryable: bool = False,
        status_code: int = 400,
        details: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(message)
        self.message = message
        self.error_code = error_code
        self.stage = stage
        self.retryable = retryable
        self.status_code = status_code
        self.details = details or {}

    def to_payload(self) -> dict[str, Any]:
        """Serialize error to the stable structured API error envelope."""
        return {
            "ok": False,
            "error_code": self.error_code,
            "message": self.message,
            "stage": self.stage,
            "retryable": self.retryable,
            "details": self.details,
        }


async def studio_error_handler(_request: Request, exc: StudioError) -> JSONResponse:
    """FastAPI exception handler for `StudioError`."""
    return JSONResponse(status_code=exc.status_code, content=exc.to_payload())
