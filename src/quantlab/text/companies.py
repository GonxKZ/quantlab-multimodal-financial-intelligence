"""The companies whose notices are kept: all that ever had the symbol of a member of the universe."""

import polars as pl

from quantlab.config import environment
from quantlab.errors import ConfigError


def listed() -> frozenset[int]:
    """Their numbers at the SEC. The list is wide on purpose: which one was a member, and when, is decided later."""
    file = environment().configs / "text" / "companies.csv"
    try:
        rows = pl.read_csv(file, schema={"symbol": pl.String(), "cik": pl.Int64()})
    except (OSError, pl.exceptions.PolarsError) as error:
        raise ConfigError(f"{file}: it is not a list of symbols and companies") from error
    return frozenset(rows["cik"].drop_nulls().to_list())
