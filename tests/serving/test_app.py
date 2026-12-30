"""The API as somebody finds it: a server on a port, and what it answers to good and bad questions."""

import json
import os
import socket
from collections.abc import Callable, Iterator
from contextlib import AbstractContextManager
from dataclasses import replace
from datetime import date
from pathlib import Path
from threading import Event, Thread
from typing import Any

import httpx
import numpy as np
import polars as pl
import pytest

from quantlab import models
from quantlab.contracts.forecasts import ALPHAS, LEVELS, Forecast
from quantlab.contracts.models import ModelSpec
from quantlab.contracts.panel import Panel
from quantlab.registry.loaded import Loaded
from quantlab.registry.store import Registry
from quantlab.serving.service import Service
from quantlab.workspace import Workspace

type Build = Callable[..., Service]
type Serve = Callable[..., AbstractContextManager[httpx.Client]]

BODY = {"model": "volatility@champion", "asset": "SPX", "origin": "2014-12-19", "horizons": [1, 21], "levels": [0.5]}


def ask(client: httpx.Client, **changes: object) -> httpx.Response:
    return client.post("/v1/forecasts", json=BODY | changes)


def problem(answer: httpx.Response, status: int) -> dict[str, Any]:
    """The body of an error, which always has the same shape."""
    assert answer.status_code == status, answer.text
    assert answer.headers["content-type"] == "application/problem+json"
    told = answer.json()
    assert told["status"] == status
    assert told["title"]
    assert told["detail"]
    return told


@pytest.mark.parametrize("day", ["2014-03-05", "2014-10-31", "2014-11-03", "2014-12-19"])
def test_it_says_what_the_study_says(serve: Serve, longer: Workspace, day: str) -> None:
    """The version ends on 2014-10-31. The study that goes on after that day says the same as the service."""
    panel = longer.panel("B")
    study = longer.forecast(longer.method("steady"), "B", panel)
    (row,) = np.flatnonzero(panel.sessions[study.origins] == np.datetime64(day))
    assert study.variance is not None
    assert study.quantiles is not None
    assert study.shortfall is not None
    with serve() as client:
        for column in np.flatnonzero(panel.members[study.origins[row]]):
            answer = ask(client, asset=panel.symbols[column], origin=day, horizons=[1, 5, 21], levels=LEVELS).json()
            assert answer["asset_id"] == panel.assets[column]
            assert answer["origin"] == day
            assert [ahead["horizon"] for ahead in answer["forecasts"]] == [1, 5, 21]
            for h, ahead in enumerate(answer["forecasts"]):
                assert ahead["variance"] == pytest.approx(study.variance[row, column, h], rel=1e-6)
                for name, levels in (("quantiles", LEVELS), ("shortfall", ALPHAS)):
                    assert [each["level"] for each in ahead[name]] == list(levels)
                    wanted = getattr(study, name)[row, column, h].tolist()
                    assert [each["value"] for each in ahead[name]] == pytest.approx(wanted, rel=1e-6)


def test_the_answer_says_where_it_comes_from(serve: Serve) -> None:
    with serve() as client:
        answer = ask(client).json()
        assert answer["model"] == {"name": "volatility", "version": 1}
        assert answer["data"] == {"version": "synthetic-0", "until": "2016-12-30T21:00:00Z"}
        assert answer["warnings"] == []
        assert ask(client, model="volatility").json() == answer
        assert ask(client, model="volatility@1").json() == answer
        narrow = ask(client, model="volatility@2", levels=[0.05]).json()
        wide = ask(client, model="volatility@1", levels=[0.05]).json()
        ratio = narrow["forecasts"][0]["quantiles"][0]["value"] / wide["forecasts"][0]["quantiles"][0]["value"]
        assert ratio == pytest.approx(0.7 / 1.1, rel=1e-3)


def test_what_nobody_sends_has_a_default(serve: Serve) -> None:
    with serve() as client:
        plain = {name: value for name, value in BODY.items() if name not in {"horizons", "levels"}}
        answer = client.post("/v1/forecasts", json=plain).json()
        assert [ahead["horizon"] for ahead in answer["forecasts"]] == [1, 5, 21]
        assert [each["level"] for each in answer["forecasts"][0]["quantiles"]] == list(LEVELS)


@pytest.mark.parametrize("number", ["NaN", "1e999", "-Infinity"])
@pytest.mark.parametrize("field", ["levels", "horizons"])
def test_a_number_that_json_cannot_write_is_not_repeated(serve: Serve, field: str, number: str) -> None:
    body = json.dumps(BODY | {field: ["here"]}).replace('"here"', number)
    with serve() as client:
        answer = client.post("/v1/forecasts", content=body, headers={"Content-Type": "application/json"})
        told = problem(answer, 422)
        assert told["errors"][0]["field"] == f"{field}.0"
        assert not any(word in answer.text.lower() for word in ("nan", "inf", "1e999"))


@pytest.mark.parametrize(
    ("body", "field"),
    [
        ({"asset": "spx-4d1f"}, "asset"),
        ({"asset": ["4d1f"]}, "asset"),
        ({"origin": "yesterday-4d1f"}, "origin"),
        ({"horizons": [2]}, "horizons.0"),
        ({"horizons": []}, "horizons"),
        ({"horizons": [1] * 4}, "horizons"),
        ({"levels": [0.123]}, "levels.0"),
        ({"model": "4d1f" * 30}, "model"),
        ({"variance-4d1f": "4d1f"}, "body"),
        ({"4d1f": [1] * 900}, "body"),
    ],
)
def test_a_wrong_question_is_not_repeated(serve: Serve, body: dict[str, object], field: str) -> None:
    with serve() as client:
        answer = ask(client, **body)
        told = problem(answer, 422)
        assert [each["field"] for each in told["errors"]] == [field]
        assert "4d1f" not in answer.text


@pytest.mark.parametrize("body", [b"", b"{", b"[" * 4000, b"null", b"[]", b'"4d1f"', b"\xff\xfe"])
def test_what_is_not_a_question(serve: Serve, body: bytes) -> None:
    with serve() as client:
        answer = client.post("/v1/forecasts", content=body, headers={"Content-Type": "application/json"})
        assert answer.status_code in {400, 422}
        problem(answer, answer.status_code)
        assert "4d1f" not in answer.text
        assert ask(client).status_code == 200


def test_a_long_body_is_not_read(serve: Serve) -> None:
    padded = json.dumps(BODY).encode().ljust(4096)

    def in_pieces(body: bytes) -> Iterator[bytes]:
        for start in range(0, len(body), 500):
            yield body[start : start + 500]

    headers = {"Content-Type": "application/json"}
    with serve() as client:
        assert client.post("/v1/forecasts", content=padded, headers=headers).status_code == 200
        problem(client.post("/v1/forecasts", content=padded + b" ", headers=headers), 413)
        problem(client.post("/v1/forecasts", content=in_pieces(padded + b" " * 900), headers=headers), 413)


def test_who_finds_no_place_is_told_when_to_come_back(serve: Serve, monkeypatch: pytest.MonkeyPatch) -> None:
    """While one forecast is calculated, what is in memory is still answered and anybody can see that it is alive."""
    honest, busy, go = Loaded.forecast, Event(), Event()

    def slow(self: Loaded, last: date) -> tuple[Panel, Forecast]:
        if last == date(2014, 12, 18):
            busy.set()
            assert go.wait(60)
        return honest(self, last)

    monkeypatch.setattr(Loaded, "forecast", slow)
    with serve() as client:
        assert ask(client).status_code == 200
        first: list[int] = []
        waiting = Thread(target=lambda: first.append(ask(client, origin="2014-12-18").status_code))
        waiting.start()
        assert busy.wait(60)
        try:
            for origin in ("2014-12-17", "2014-12-18"):
                answer = ask(client, origin=origin)
                problem(answer, 503)
                assert int(answer.headers["Retry-After"]) >= 1
            assert ask(client).status_code == 200
            assert client.get("/health/live").status_code == 200
        finally:
            go.set()
            waiting.join()
        assert first == [200]
        assert ask(client, origin="2014-12-17").status_code == 200


def test_the_same_question_is_calculated_once(serve: Serve, monkeypatch: pytest.MonkeyPatch) -> None:
    honest, asked = Loaded.forecast, list[date]()

    def counted(self: Loaded, last: date) -> tuple[Panel, Forecast]:
        asked.append(last)
        return honest(self, last)

    monkeypatch.setattr(Loaded, "forecast", counted)
    with serve() as client:
        for asset in ("SPX", "GLX", "AAA", "SPX"):
            assert ask(client, asset=asset).status_code == 200
        assert asked == [date(2014, 12, 19)]


@pytest.mark.parametrize(
    ("changes", "detail"),
    [
        ({"asset": "NOBODY"}, "did not trade in the universe"),
        ({"asset": "D9"}, "did not trade in the universe"),  # it has prices, and no place among the most traded
        ({"asset": "CCC", "origin": "2016-06-01"}, "it needs a new one"),  # another company with an old symbol
        ({"origin": "2014-12-20"}, "does not open"),
        ({"origin": "2014-12-25"}, "does not open"),
        ({"origin": "2012-12-31"}, "says nothing before 2013-01-02"),
        ({"origin": "1999-12-31"}, "says nothing before"),
        ({"model": "volatility@7"}, "no version 7"),
        ({"model": "volatility@best"}, "nobody has said which version"),
        ({"model": "nothing"}, "nobody has said which version"),
        ({"model": "../registry/volatility@1"}, "the name of a model is made of"),
        ({"model": "volatility@../../1"}, "asked for by its name"),
    ],
)
def test_there_is_nothing_there(serve: Serve, changes: dict[str, object], detail: str) -> None:
    with serve() as client:
        assert detail in problem(ask(client, **changes), 404)["detail"]


def test_a_symbol_is_of_who_has_it_that_day(serve: Serve) -> None:
    with serve() as client:
        assert ask(client, asset="CCC").json()["asset_id"] == "S002"


def test_the_sealed_period_is_closed_here_too(serve: Serve) -> None:
    with serve() as client:
        assert "plan" in problem(ask(client, origin="2016-07-01"), 403)["detail"]


def test_a_model_that_nobody_may_serve_is_not_served(serve: Serve, monkeypatch: pytest.MonkeyPatch) -> None:
    before = models.get

    def corrected(name: str) -> ModelSpec[Any]:
        spec = before(name)
        return replace(spec, card=spec.card.model_copy(update={"servable": False}))

    monkeypatch.setattr(models, "get", corrected)
    with serve() as client:
        assert "cannot be served" in problem(ask(client), 403)["detail"]
        assert "cannot be served" in problem(client.get("/health/ready"), 503)["detail"]


def test_a_changed_byte_stops_the_service_and_it_says_so(serve: Serve, registry: Registry) -> None:
    """Also when the model is already in memory. With the byte back in its place, everything goes on."""
    (weights,) = (registry.folder / "volatility/000001").rglob("model.npz")
    whole = weights.read_bytes()
    with serve() as client:
        assert client.get("/health/ready").json() == {"status": "ready"}
        assert ask(client).status_code == 200
        weights.write_bytes(whole[:100] + bytes([whole[100] ^ 1]) + whole[101:])
        assert "model.npz" in problem(client.get("/health/ready"), 503)["models"]["volatility"]
        assert "model.npz" in problem(ask(client), 503)["detail"]
        assert client.get("/health/live").status_code == 200
        weights.write_bytes(whole)
        assert client.get("/health/ready").status_code == 200
        assert ask(client).status_code == 200


def test_a_link_inside_the_registry_leads_nowhere(serve: Serve, registry: Registry, tmp_path: Path) -> None:
    outside = tmp_path / "outside"
    (registry.folder / "volatility").rename(outside)
    (registry.folder / "volatility").symlink_to(outside)
    with serve() as client:
        for answer in (ask(client, model="volatility@1"), client.get("/v1/models/volatility")):
            assert "is a link" in problem(answer, 503)["detail"]


def test_an_empty_registry_is_not_ready(serve: Serve, build: Build, registry: Registry) -> None:
    (registry.folder / "volatility/log.jsonl").unlink()
    (registry.folder / "reference.log_har/log.jsonl").unlink()
    with serve(build()) as client:
        assert "nobody has said which version is the champion" in problem(client.get("/health/ready"), 503)["detail"]


def without_the_last(bars: pl.DataFrame) -> pl.DataFrame:
    return bars.filter(pl.col("session") < date(2014, 12, 19))


def with_a_gap(bars: pl.DataFrame) -> pl.DataFrame:
    return bars.filter(pl.col("session") != date(2014, 12, 2))


def with_one_twice(bars: pl.DataFrame) -> pl.DataFrame:
    return pl.concat([bars, bars.filter(pl.col("session") == date(2014, 12, 2))])


@pytest.mark.parametrize(
    ("prices", "status", "detail"),
    [
        (without_the_last, 404, "the session of 2014-12-19 has not arrived: the last one is 2014-12-18"),
        (with_a_gap, 503, "there are no prices in 1 session: 2014-12-02"),
        (with_one_twice, 503, "there are repeated prices in 1 session: 2014-12-02"),
    ],
)
def test_without_whole_prices_nothing_is_said_and_it_says_why(
    serve: Serve, build: Build, prices: Callable[[pl.DataFrame], pl.DataFrame], status: int, detail: str
) -> None:
    with serve(build(prices=prices)) as client:
        assert problem(ask(client), status)["detail"] == detail
        assert ask(client, origin="2014-12-01").status_code == 200  # the days before are as they were


def test_an_open_alarm_goes_with_every_answer(serve: Serve, registry: Registry) -> None:
    with serve() as client:
        assert ask(client).json()["warnings"] == []
        told = "at 1 session its intervals are too narrow"
        registry.write("volatility", "alarm", 1, told, "monitor", session=date(2014, 12, 18))
        (warning,) = ask(client).json()["warnings"]
        assert warning["kind"] == "review"
        assert told in warning["detail"]
        assert ask(client, model="volatility@2").json()["warnings"] == []
        registry.write("volatility", "decided", 1, "it was one bad week", "me", session=date(2014, 12, 18))
        assert ask(client).json()["warnings"] == []


def test_a_fit_grows_old(serve: Serve) -> None:
    """The study fits it again every 63 sessions, 21 after the last outcome that it sees."""
    with serve() as client:
        assert ask(client, origin="2015-02-04").json()["warnings"] == []
        (warning,) = ask(client, origin="2015-02-05").json()["warnings"]
        assert warning["kind"] == "old_fit"
        assert "fitted 85 sessions ago" in warning["detail"]


def test_it_shows_what_is_in_the_registry(serve: Serve) -> None:
    with serve() as client:
        shelves = {shelf["name"]: shelf for shelf in client.get("/v1/models").json()}
        assert shelves.keys() == {"volatility", "reference.log_har"}
        shelf = client.get("/v1/models/volatility").json()
        assert shelf == shelves["volatility"]
        assert shelf["aliases"] == {"champion": 1}
        assert [entry["reason"] for entry in shelf["history"]] == ["the first one"]
        first, second = shelf["versions"]
        assert (first["version"], second["version"]) == (1, 2)
        assert first["parts"]["reference.log_har"]["servable"] is True
        assert first["last_origin"] == "2014-10-31"
        assert first["review"] is None
        for name in ("nothing", "..", "%2e%2e%2fregistry%2fvolatility"):
            problem(client.get(f"/v1/models/{name}"), 404)


def test_the_key_opens_everything_but_the_health(serve: Serve) -> None:
    with serve(key="a long secret") as client:
        for headers in ({}, {"Authorization": "Bearer another"}, {"Authorization": "a long secret"}):
            answer = client.post("/v1/forecasts", content=b"{", headers=headers)  # nobody looks at the body
            problem(answer, 401)
            assert answer.headers["WWW-Authenticate"] == "Bearer"
        for path in ("/v1/models", "/metrics", "/openapi.json", "/nowhere"):
            problem(client.get(path), 401)
        assert client.get("/health/live").status_code == 200
        assert client.get("/health/ready").status_code == 200
        client.headers["Authorization"] = "Bearer a long secret"
        assert ask(client).status_code == 200
        assert client.get("/metrics").status_code == 200


def test_the_measures_count_by_route(serve: Serve, registry: Registry) -> None:
    with serve() as client:
        ask(client)
        ask(client, asset="NOBODY")
        client.get("/a-place-that-somebody-made-up")
        client.get("/v1/models/volatility")
        registry.write("volatility", "alarm", 1, "it fails", "monitor", session=date(2014, 12, 18))
        lines = client.get("/metrics").text.splitlines()
    for line in (
        'quantlab_requests_total{route="/v1/forecasts",status="200"} 1.0',
        'quantlab_requests_total{route="/v1/forecasts",status="404"} 1.0',
        'quantlab_requests_total{route="/v1/models/{name}",status="200"} 1.0',
        'quantlab_requests_total{route="none",status="404"} 1.0',
        'quantlab_champion_version{model="volatility"} 1.0',
        'quantlab_under_review{model="volatility"} 1.0',
        'quantlab_under_review{model="reference.log_har"} 0.0',
        "quantlab_data_until_timestamp_seconds 1.483131600e+09",
    ):
        assert line in lines
    assert not any("made-up" in line for line in lines)


def test_a_mistake_of_the_code_tells_nothing(serve: Serve, monkeypatch: pytest.MonkeyPatch) -> None:
    honest, failures = Loaded.forecast, [RuntimeError("a detail of the inside")]

    def broken(self: Loaded, last: date) -> tuple[Panel, Forecast]:
        if failures:
            raise failures.pop()
        return honest(self, last)

    monkeypatch.setattr(Loaded, "forecast", broken)
    with serve() as client:
        answer = ask(client)
        problem(answer, 500)
        assert "inside" not in answer.text
        assert ask(client).status_code == 200  # the turn of the request that failed is free again


def test_it_sends_nothing_although_the_environment_asks_for_it(serve: Serve, monkeypatch: pytest.MonkeyPatch) -> None:
    """FastAPI exports traces and measures by itself when somebody sets this variable."""
    with socket.create_server(("127.0.0.1", 0)) as collector:
        monkeypatch.setenv("FASTAPI_OTEL_AUTO_CONFIGURE", "true")
        monkeypatch.setenv("OTEL_EXPORTER_OTLP_ENDPOINT", f"http://127.0.0.1:{collector.getsockname()[1]}")
        with serve() as client:
            assert ask(client).status_code == 200
        collector.settimeout(0)
        with pytest.raises(BlockingIOError):
            collector.accept()
    assert os.environ["FASTAPI_OTEL_AUTO_CONFIGURE"] == "true"
