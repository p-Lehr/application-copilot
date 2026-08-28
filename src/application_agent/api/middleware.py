"""Technical HTTP middleware; no domain concerns belong here."""

import re
from time import perf_counter
from typing import Final
from uuid import uuid4

from starlette.types import ASGIApp, Message, Receive, Scope, Send

from application_agent.observability import bind_context, clear_context, get_logger

REQUEST_ID_HEADER: Final = b"x-request-id"
_VALID_REQUEST_ID = re.compile(r"^[A-Za-z0-9._:-]{1,128}$")
_QUIET_OPERATIONAL_PATHS: Final = frozenset({"/health", "/metrics", "/ready"})
logger = get_logger(__name__)


def valid_request_id(value: str | None) -> bool:
    return value is not None and _VALID_REQUEST_ID.fullmatch(value) is not None


class RequestContextMiddleware:
    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        clear_context()
        headers = dict(scope["headers"])
        incoming = headers.get(REQUEST_ID_HEADER, b"").decode("ascii", errors="ignore")
        request_id = incoming if valid_request_id(incoming) else str(uuid4())
        bind_context(request_id=request_id)
        method = scope["method"]
        path = scope["path"]
        started_at = perf_counter()
        status_code = 500
        quiet_operational_request = path in _QUIET_OPERATIONAL_PATHS
        if not quiet_operational_request:
            logger.info("http.request.started", http_method=method, http_path=path)

        async def send_with_request_id(message: Message) -> None:
            nonlocal status_code
            if message["type"] == "http.response.start":
                status_code = message["status"]
                response_headers = list(message.get("headers", []))
                response_headers.append((REQUEST_ID_HEADER, request_id.encode("ascii")))
                message["headers"] = response_headers
            await send(message)

        try:
            await self.app(scope, receive, send_with_request_id)
        finally:
            duration_ms = round((perf_counter() - started_at) * 1000, 3)
            if quiet_operational_request:
                if status_code >= 400:
                    logger.warning(
                        "http.probe.failed",
                        http_method=method,
                        http_path=path,
                        http_status_code=status_code,
                        duration_ms=duration_ms,
                    )
            else:
                logger.info(
                    "http.request.completed",
                    http_method=method,
                    http_path=path,
                    http_status_code=status_code,
                    duration_ms=duration_ms,
                )
            clear_context()
