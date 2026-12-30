"""What the service allows itself on this machine. Where it listens and its key are in `quantlab.config.Settings`."""

from pydantic import Field, ValidationError
from pydantic_settings import BaseSettings, SettingsConfigDict

from quantlab.errors import ConfigError


class Limits(BaseSettings):
    """`QUANTLAB_SERVE_WAIT`, `QUANTLAB_SERVE_BODY`…"""

    model_config = SettingsConfigDict(env_prefix="QUANTLAB_SERVE_", extra="forbid", frozen=True)

    wait: float = Field(default=0.25, ge=0)  # seconds that a request waits for its turn to calculate
    body: int = Field(default=4096, ge=1)  # bytes of a request: the longest one that makes sense takes 300
    closes: int = Field(default=64, ge=1)  # closes whose answers stay in memory, with all their assets
    versions: int = Field(default=4, ge=1)  # models in memory at once


def limits() -> Limits:
    try:
        return Limits()
    except ValidationError as error:
        wrong = [f"QUANTLAB_SERVE_{'_'.join(map(str, each['loc'])).upper()}: {each['msg']}" for each in error.errors()]
        raise ConfigError("; ".join(wrong)) from error
