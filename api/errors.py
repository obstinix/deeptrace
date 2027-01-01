"""Every failed request gets the same answer: {"error": {"code", "message", "hint"}}.

Routes raise HTTPException as usual. Its detail is the message, or problem(...) for a more exact code.
"""
from __future__ import annotations

import logging

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel
from slowapi.errors import RateLimitExceeded
from starlette.exceptions import HTTPException

log = logging.getLogger("deeptrace")


class Problem(BaseModel):
    code: str
    message: str
    hint: str


class ErrorAnswer(BaseModel):
    error: Problem


# status: (code, what to do about it)
BY_STATUS = {
    400: ("bad_request", "Check the values you sent against /docs."),
    401: ("unauthorized", "Send a valid key in the X-API-Key header. Keys are made with scripts/create_admin_key.py or POST /api/keys."),
    403: ("forbidden", "Use a key whose tier includes this, or ask an admin for one."),
    404: ("not_found", "Check the address and the id. Job results are deleted after a while."),
    405: ("method_not_allowed", "Check the HTTP method against /docs."),
    409: ("conflict", "Look at the current state and decide again."),
    413: ("file_too_large", "Send a smaller file, or use a key with a higher limit."),
    415: ("unsupported_type", "Photos can be JPEG, PNG or WebP. Set the file's content type."),
    422: ("invalid_request", "Check the parameters against /docs."),
    429: ("rate_limited", "Wait, then try again. The X-RateLimit headers show your limits."),
    503: ("unavailable", "See /api/health. If model files are missing, run: git lfs pull"),
}
CODES = {
    "bad_request": (400, "A value does not fit, or the file is not a readable picture. The message says which."),
    "webhook_address_refused": (400, "The webhook address is not https, cannot be found, or points to a private network."),
    "unauthorized": (401, "The key is missing, wrong or was revoked."),
    "forbidden": (403, "The key's tier does not include this endpoint."),
    "not_found": (404, "There is nothing at this address or with this id."),
    "job_not_found": (404, "This key has no job with that id, or the job is too old."),
    "webhook_not_found": (404, "This key has no webhook with that id."),
    "method_not_allowed": (405, "The address exists, but not for this HTTP method."),
    "conflict": (409, "The request does not fit the current state."),
    "too_many_webhooks": (409, "The key already has 10 webhooks."),
    "file_too_large": (413, "The file is larger than the key's tier allows."),
    "unsupported_type": (415, "The file type is not supported."),
    "invalid_request": (422, "A parameter or field is missing or has a wrong value. The message names it."),
    "no_face": (422, "No face was found, so nothing was scored."),
    "rate_limited": (429, "Too many requests. The Retry-After header says how long to wait."),
    "too_many_jobs": (429, "The key already has as many unfinished jobs as its tier allows."),
    "server_error": (500, "Something failed on the server. Its log has the cause."),
    "unavailable": (503, "A model could not be loaded. Usually the model files are missing: run git lfs pull."),
    "audio_unavailable": (503, "No audio checkpoint is installed."),
    "queue_unavailable": (503, "The server cannot reach Redis."),
    "webhooks_not_configured": (503, "The server has no key for webhook secrets."),
}


def possible(*codes: str) -> dict[str, list[str]]:
    return {"x-errors": [code for code in CODES if code in codes]}


FALLBACK = ("server_error", "Look in the server's log for the cause.")


def problem(code: str, message: str, hint: str) -> dict[str, str]:
    """Use as HTTPException(detail=...) when the status alone does not say enough."""
    return Problem(code=code, message=message, hint=hint).model_dump()


def answer(status: int, detail: object, headers: dict[str, str] | None = None) -> JSONResponse:
    code, hint = BY_STATUS.get(status, FALLBACK)
    error = detail if isinstance(detail, dict) else problem(code, str(detail), hint)
    return JSONResponse({"error": error}, status_code=status, headers=headers)


def install(app: FastAPI) -> None:
    @app.exception_handler(HTTPException)
    async def refused(_: Request, exc: HTTPException) -> JSONResponse:
        return answer(exc.status_code, exc.detail, dict(exc.headers) if exc.headers else None)

    @app.exception_handler(RequestValidationError)
    async def invalid(_: Request, exc: RequestValidationError) -> JSONResponse:
        # Names the field and the reason, and never repeats the value that was sent
        reasons = "; ".join(f"{'.'.join(str(part) for part in e['loc'])}: {e['msg']}" for e in exc.errors())
        return answer(422, reasons)

    @app.exception_handler(RateLimitExceeded)
    async def too_many(_: Request, exc: RateLimitExceeded) -> JSONResponse:
        return answer(429, f"Too many requests: {exc.detail}", {"Retry-After": "60"})

    @app.exception_handler(Exception)
    async def crashed(request: Request, exc: Exception) -> JSONResponse:
        log.error("%s %s failed", request.method, request.url.path, exc_info=exc)
        return answer(500, "Something went wrong on the server.")
