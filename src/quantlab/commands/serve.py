"""The API on this machine."""

from argparse import ArgumentParser, Namespace

from quantlab.contracts.components import Command
from quantlab.errors import UserError

EXTRA = {"fastapi", "prometheus_client", "starlette", "uvicorn"}


def configure(parser: ArgumentParser) -> None:
    parser.add_argument("--data-version", help="other tables than the ones of the protocol: the newest ones")


def run(arguments: Namespace) -> int:
    try:
        import uvicorn

        from quantlab.serving.app import create
    except ModuleNotFoundError as error:
        if error.name not in EXTRA:
            raise
        raise UserError("the service has its own libraries: uv sync --extra serve") from error
    import logging

    from quantlab.monitoring.rules import rules
    from quantlab.registry.store import Registry
    from quantlab.serving.service import Service
    from quantlab.serving.settings import limits
    from quantlab.workspace import Workspace

    space, limited = Workspace.open(data_version=arguments.data_version), limits()
    settings = space.settings
    service = Service(space, Registry(settings.registry), rules(settings.configs), limited)
    for name, problem in service.problems().items():  # it reads every champion now, and not in the first request
        logging.getLogger("quantlab").warning("%s cannot answer: %s", name, problem)
    key = settings.api_key.get_secret_value() if settings.api_key else None
    uvicorn.run(create(service, key, limited.body), host=settings.host, port=settings.port, server_header=False)
    return 0


SPEC = Command("answer forecasts over HTTP", configure, run)
