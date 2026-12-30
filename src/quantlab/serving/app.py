"""The web around `quantlab.serving.service`: routes, statuses, the key, the limits and the measures."""

import secrets
import time
from collections.abc import Mapping
from http import HTTPStatus
from typing import Final

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, Response
from prometheus_client import CONTENT_TYPE_LATEST, CollectorRegistry, Counter, Gauge, Histogram, generate_latest
from starlette.exceptions import HTTPException
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from quantlab.errors import UserError
from quantlab.registry.promotion import UnservableError
from quantlab.registry.store import CHAMPION, AlteredVersionError
from quantlab.runs import AlteredRunError
from quantlab.serving.contract import Answer, Question, Shelf
from quantlab.serving.service import BrokenDataError, BusyError, Service
from quantlab.walkforward import SealedPeriodError

OPEN: Final = frozenset({"/health/live", "/health/ready"})  # whoever restarts the service has no key
STATUS: Final[tuple[tuple[type[Exception], HTTPStatus], ...]] = (  # the first one that fits
    (BusyError, HTTPStatus.SERVICE_UNAVAILABLE),
    (BrokenDataError, HTTPStatus.SERVICE_UNAVAILABLE),
    (AlteredVersionError, HTTPStatus.SERVICE_UNAVAILABLE),
    (AlteredRunError, HTTPStatus.SERVICE_UNAVAILABLE),
    (UnservableError, HTTPStatus.FORBIDDEN),
    (SealedPeriodError, HTTPStatus.FORBIDDEN),
    (LookupError, HTTPStatus.NOT_FOUND),
)
SHOWN: Final = 20  # mistakes of a body that are told
SILENT: Final = {  # FastAPI can send traces by itself, with variables of the environment that somebody else set
    "auto_configure": False,
    "tracing": False,
    "metrics": False,
    "logs": False,
    "operation_spans": False,
}


def create(service: Service, key: str | None, body: int) -> FastAPI:
    """`key` opens everything but the health of the service; without one, whoever arrives may ask."""
    measures = Measures()
    app = FastAPI(title="quantlab", docs_url=None, redoc_url=None, max_body_size=body, telemetry=SILENT)
    app.add_middleware(Gate, key=key, body=body)
    app.add_middleware(Measured, measures=measures)
    app.add_exception_handler(RequestValidationError, _invalid)
    app.add_exception_handler(HTTPException, _refused)
    app.add_exception_handler(UserError, _told)
    app.add_exception_handler(Exception, _broken)

    async def live() -> dict[str, str]:
        """The process answers. It does not wait for a thread, because all of them may be busy."""
        return {"status": "alive"}

    def ready() -> Response:
        """Every champion is in memory and nobody has touched its files."""
        if problems := service.problems():
            detail = "; ".join(f"{name}: {problem}" for name, problem in problems.items())
            return _problem(HTTPStatus.SERVICE_UNAVAILABLE, detail, {"models": problems})
        return JSONResponse({"status": "ready"})

    def models() -> tuple[Shelf, ...]:
        return service.shelves()

    def model(name: str) -> Shelf:
        return service.shelf(name)

    def forecast(question: Question) -> Answer:
        return service.answer(question)

    def metrics() -> Response:
        return Response(measures.written(service), media_type=CONTENT_TYPE_LATEST)

    app.add_api_route("/health/live", live, methods=["GET"])
    app.add_api_route("/health/ready", ready, methods=["GET"], response_model=None)
    app.add_api_route("/v1/models", models, methods=["GET"])
    app.add_api_route("/v1/models/{name}", model, methods=["GET"])
    app.add_api_route("/v1/forecasts", forecast, methods=["POST"])
    app.add_api_route("/metrics", metrics, methods=["GET"], response_model=None)
    return app


class Gate:
    """The key and the size of a request, before anybody reads its body."""

    def __init__(self, app: ASGIApp, key: str | None, body: int) -> None:
        self._app, self._body = app, body
        self._key = None if key is None else f"Bearer {key}".encode()

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        refusal = self._refusal(scope) if scope["type"] == "http" else None
        await (refusal or self._app)(scope, receive, send)

    def _refusal(self, scope: Scope) -> Response | None:
        headers = dict[bytes, bytes](scope["headers"])
        if self._key and scope["path"] not in OPEN:
            given = headers.get(b"authorization", b"")
            if not secrets.compare_digest(given, self._key):
                detail = "send the key of the service in the header Authorization, after the word Bearer"
                return _problem(HTTPStatus.UNAUTHORIZED, detail, headers={"WWW-Authenticate": "Bearer"})
        if int(headers.get(b"content-length", b"0")) > self._body:
            return _problem(HTTPStatus.REQUEST_ENTITY_TOO_LARGE, f"a request has {self._body} bytes at most")
        return None


class Measures:
    def __init__(self) -> None:
        self._registry = CollectorRegistry()
        self.requests = Counter(
            "quantlab_requests", "Requests by route and status", ["route", "status"], registry=self._registry
        )
        self.seconds = Histogram(
            "quantlab_request_seconds",
            "How long each route takes",
            ["route"],
            buckets=(0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1, 2.5, 5, 10, 30),
            registry=self._registry,
        )
        self._champion = Gauge(
            "quantlab_champion_version", "Version that answers for each model", ["model"], registry=self._registry
        )
        self._review = Gauge(
            "quantlab_under_review", "1 while nobody has decided about an alarm", ["model"], registry=self._registry
        )
        self._until = Gauge(
            "quantlab_data_until_timestamp_seconds", "Last close that there is in the data", registry=self._registry
        )

    def written(self, service: Service) -> bytes:
        self._until.set(service.until.timestamp())
        for name in service.registry.names():
            version = service.registry.aliases(name).get(CHAMPION)
            if version is not None:
                self._champion.labels(name).set(version)
                self._review.labels(name).set(service.registry.review(name, version) is not None)
        return generate_latest(self._registry)


class Measured:
    """Counts by the route that a request took and not by its address, which the caller chooses."""

    def __init__(self, app: ASGIApp, measures: Measures) -> None:
        self._app, self._measures = app, measures

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self._app(scope, receive, send)
            return
        began, status = time.perf_counter(), 500

        async def noted(message: Message) -> None:
            nonlocal status
            if message["type"] == "http.response.start":
                status = message["status"]
            await send(message)

        try:
            await self._app(scope, receive, noted)
        finally:
            route: str = getattr(scope.get("route"), "path", "none")
            self._measures.requests.labels(route, str(status)).inc()
            self._measures.seconds.labels(route).observe(time.perf_counter() - began)


def _problem(
    status: int, detail: str, more: Mapping[str, object] | None = None, headers: Mapping[str, str] | None = None
) -> JSONResponse:
    """An error as RFC 9457 writes it."""
    written = {"type": "about:blank", "title": HTTPStatus(status).phrase, "status": status, "detail": detail}
    return JSONResponse({**written, **(more or {})}, status, dict(headers or {}), media_type="application/problem+json")


def _told(_: Request, error: Exception) -> JSONResponse:
    status = next((status for kind, status in STATUS if isinstance(error, kind)), HTTPStatus.INTERNAL_SERVER_ERROR)
    if isinstance(error, BusyError):
        return _problem(status, str(error), headers={"Retry-After": str(error.seconds)})
    if isinstance(error, BrokenDataError):
        return _problem(status, str(error), {"faults": [fault.model_dump(mode="json") for fault in error.faults]})
    return _problem(status, str(error))


def _invalid(_: Request, error: Exception) -> JSONResponse:
    """Which field is wrong and why, without what came in it: a NaN cannot be written in JSON."""
    if not isinstance(error, RequestValidationError):
        raise TypeError(error)
    mistakes = [
        {"field": _field(each["type"], each["loc"]), "type": each["type"], "message": each["msg"]}
        for each in error.errors()[:SHOWN]
    ]
    return _problem(HTTPStatus.UNPROCESSABLE_ENTITY, "this is not a question for the service", {"errors": mistakes})


def _field(kind: str, place: tuple[int | str, ...]) -> str:
    """The name of an unknown field was chosen by the caller, so it is not told either."""
    known = place[1:-1] if kind == "extra_forbidden" else () if kind == "json_invalid" else place[1:]
    return ".".join(map(str, known)) or "body"


def _refused(_: Request, error: Exception) -> JSONResponse:
    if not isinstance(error, HTTPException):
        raise TypeError(error)
    return _problem(error.status_code, HTTPStatus(error.status_code).description or "refused", headers=error.headers)


def _broken(_: Request, error: Exception) -> JSONResponse:
    return _problem(HTTPStatus.INTERNAL_SERVER_ERROR, "something failed here: the log of the service says what")
