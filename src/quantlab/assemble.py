"""Build a panel from the stored tables. Real data and the synthetic world go through the same code."""

from collections.abc import Sequence
from dataclasses import replace
from datetime import date

import numpy as np
import polars as pl

from quantlab import sessions
from quantlab.contracts.components import FeatureSpec
from quantlab.contracts.forecasts import Forecast
from quantlab.contracts.panel import AssetKind, Compact, Days, Documents, Matrix, Panel, Rows
from quantlab.contracts.tables import Quality, Table, TableError, TableReader
from quantlab.discovery import load
from quantlab.errors import ConfigError
from quantlab.placing import place
from quantlab.sessions import instant

GARMAN_KLASS = 2 * np.log(2) - 1


def assemble(
    tables: TableReader,
    first: date,
    last: date,
    market: str,
    features: Sequence[str] = (),
    texts: Sequence[str] = (),
    text_cutoff: date | None = None,
) -> Panel:
    """Panel of every asset that belonged to the universe at some session between `first` and `last`.

    `market` is the symbol of the fund that stands for all of it. `texts` are kinds of document, read with the vectors
    of the encoder that stopped learning on `text_cutoff`.
    """
    days, closes = sessions.between(first, last)
    known = instant(closes[-1])
    members = tables.scan(Table.UNIVERSE_MEMBER, known).collect().sort("formation", "rank")
    members = members.filter(pl.col("valid_to").is_null() | (pl.col("valid_to") >= first))
    names = tables.scan(Table.ASSET_SYMBOL, known).collect().sort("asset_id", "valid_from")
    latest = names.group_by("asset_id", maintain_order=True).last()
    kind = dict(latest.select("asset_id", "asset_type").iter_rows())
    symbol = dict(latest.select("asset_id", "symbol").iter_rows())
    assets = sorted({*members["asset_id"].to_list(), *(name for name, value in kind.items() if value != "stock")})
    bars = (
        tables.scan(Table.DAILY_BAR, known)
        .filter(pl.col("asset_id").is_in(assets) & pl.col("session").is_between(days[0].item(), days[-1].item()))
        .sort("asset_id", "session")
        .collect()
    )
    dated = bars["session"].to_numpy().astype("datetime64[D]")
    row, column = np.searchsorted(days, dated), np.searchsorted(np.asarray(assets), bars["asset_id"].to_numpy())
    if closed := int((days[row] != dated).sum()):
        raise TableError(f"{Table.DAILY_BAR}: {closed} rows have the date of a day without a session")
    _known_in_time(Table.DAILY_BAR, bars, closes[row])
    shape = (len(days), len(assets))

    def grid(values: pl.Series) -> Matrix:
        out = np.full(shape, np.nan)
        out[row, column] = values.to_numpy()
        return out

    price = {name: grid(bars[name]) for name in ("open", "high", "low", "close", "volume")}
    quality = np.zeros(shape, np.uint16)
    quality[row, column] = bars["quality"].to_numpy()
    factor, cash = np.ones(shape), np.zeros(shape)
    actions = (
        tables.scan(Table.CORPORATE_ACTION, known)
        .filter(pl.col("asset_id").is_in(assets) & pl.col("ex_date").is_between(days[0].item(), days[-1].item()))
        .sort("ex_date", pl.col("factor") == 1)  # a payment is in the shares that the split of its own day leaves
        .collect()
    )
    ex_row = np.searchsorted(days, actions["ex_date"].to_numpy().astype("datetime64[D]"))
    _known_in_time(Table.CORPORATE_ACTION, actions, closes[ex_row])
    until = _next_close(price["close"])
    for t, asset_id, ratio, paid in zip(
        ex_row, *actions.select("asset_id", "factor", "cash").get_columns(), strict=True
    ):
        asset = assets.index(asset_id)
        night = slice(t, until[t, asset] + 1)  # it lasts for as long as there is no price
        factor[night, asset] *= ratio
        cash[night, asset] = cash[night, asset] * ratio + paid
    before = _previous(price["close"])
    with np.errstate(divide="ignore", invalid="ignore"):
        overnight = np.log((price["open"] + cash) / (factor * before))
        intraday = np.log(price["close"] / price["open"])
        wide = 0.5 * np.log(price["high"] / price["low"]) ** 2 - GARMAN_KLASS * intraday**2
    wide[(quality & Quality.RANGE_INVALID) > 0] = np.nan
    rank = np.zeros(shape, np.int16)
    for start, asset_id, position, end in members.select("valid_from", "asset_id", "rank", "valid_to").iter_rows():
        rows = slice(
            int(np.searchsorted(days, np.datetime64(start))),
            len(days) if end is None else int(np.searchsorted(days, np.datetime64(end), side="right")),
        )
        rank[rows, assets.index(asset_id)] = position
    symbols = tuple(symbol[name] for name in assets)
    if market not in symbols:
        raise ConfigError(f"no asset is called '{market}'")
    panel = Panel(
        sessions=days,
        closes=closes,
        assets=tuple(assets),
        symbols=symbols,
        kinds=tuple(AssetKind(kind[name]) for name in assets),
        market=symbols.index(market),
        rank=rank,
        variance=overnight**2 + wide,
        returns=overnight + intraday,
        overnight=overnight,
        dollar_volume=price["close"] * price["volume"],
        quality=quality,
        features={},
        documents={},
        version=tables.version,
    )
    values: dict[str, Compact] = {}
    for name in features:
        for label, array in load("quantlab.features", name, FeatureSpec).compute(panel, tables).items():
            if array.shape != shape or array.dtype != np.float32:
                raise ValueError(f"{name} gives '{label}' as {array.dtype} {array.shape}, not float32 {shape}")
            values[f"{name}.{label}"] = array
    return replace(panel, features=values, documents={n: _documents(tables, panel, n, text_cutoff) for n in texts})


def with_forecast(panel: Panel, label: str, forecast: Forecast) -> Panel:
    """The same panel with what a stored run said at each close, for averages and for models that correct another."""
    if forecast.variance is None:
        raise ValueError(f"'{label}' does not predict the variance")
    added: dict[str, Compact] = {}
    for h, horizon in enumerate(forecast.horizons):
        values = np.full(panel.variance.shape, np.nan, np.float32)
        values[forecast.origins] = forecast.variance[..., h]
        added[f"forecast.{label}.variance_{horizon}"] = values
    return replace(panel, features={**panel.features, **added})


def delayed(panel: Panel, days: int) -> Panel:
    """Every feature and every text `days` sessions later than it was known. Prices stay where they are."""
    empty = {name: np.full_like(values[:days], np.nan) for name, values in panel.features.items()}
    features = {
        name: np.concatenate([empty[name], values[: len(values) - days]]) for name, values in panel.features.items()
    }
    documents = {name: replace(texts, row=texts.row + days) for name, texts in panel.documents.items()}
    return replace(panel, features=features, documents=documents).until(len(panel.sessions) - 1)


def _known_in_time(table: Table, rows: pl.DataFrame, closes: Days) -> None:
    """A price belongs to its session only if it could be read when that session closed."""
    late = int((rows["available_at"].dt.replace_time_zone(None).to_numpy() > closes).sum())
    if late:
        raise TableError(f"{table}: {late} rows were not known at the close of their own session")


def _documents(tables: TableReader, panel: Panel, kind: str, cutoff: date | None) -> Documents:
    """Vectors of one kind of text, each in the first session whose close already knew it."""
    if cutoff is None:
        raise ConfigError(f"'{kind}' needs `text_cutoff`, the day when its encoder stopped learning")
    known = instant(panel.closes[-1])
    vectors = tables.scan(Table.TEXT_VECTOR, known).filter(pl.col("encoder_cutoff") == cutoff).collect()
    if vectors.select("encoder", "max_tokens").n_unique() > 1:
        raise ValueError(f"two encoders stopped learning on {cutoff}: their vectors cannot be compared")
    texts = tables.scan(Table.DOCUMENT, known).filter(pl.col("kind") == kind).collect()
    unnumbered = texts.filter(pl.col("cik").is_null())  # a text with a number and a symbol would enter twice
    named = pl.concat([place(texts, panel, tables, "cik"), place(unnumbered, panel, tables, "symbol")])
    placed = (
        named.filter(pl.col("available_at") > instant(panel.closes[0]))
        .join(vectors.select("document_id", "vector"), on="document_id")
        .sort("available_at", "column", "document_id")
    )
    size = int(vectors["vector"].list.len()[0]) if len(vectors) else 0
    return Documents(
        row=placed["row"].to_numpy(),
        column=placed["column"].to_numpy(),
        vectors=np.asarray(placed["vector"].list.to_array(max(size, 1)).to_numpy(), np.float16).reshape(-1, size),
        encoder_cutoff=np.datetime64(cutoff),
    )


def _previous(close: Matrix) -> Matrix:
    """Last close seen before each session, across days without a price."""
    seen = np.where(np.isfinite(close), np.arange(len(close))[:, None], -1)
    last = np.vstack([np.full((1, close.shape[1]), -1), np.maximum.accumulate(seen)[:-1]])
    return np.where(last >= 0, np.take_along_axis(close, np.maximum(last, 0), 0), np.nan)


def _next_close(close: Matrix) -> Rows:
    """Row of the first close from each session on, that session included; the number of rows where there is none."""
    seen = np.where(np.isfinite(close), np.arange(len(close))[:, None], len(close))
    return np.minimum.accumulate(seen[::-1])[::-1]
