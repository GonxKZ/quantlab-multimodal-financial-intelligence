"""Who may be the champion, the version that the service answers with. Going back is moving the alias again."""

from quantlab import models
from quantlab.errors import UserError
from quantlab.registry.cards import Card
from quantlab.registry.loaded import Loaded
from quantlab.registry.store import CHAMPION, Entry, Registry
from quantlab.runs import RunStore
from quantlab.workspace import Workspace


class UnservableError(UserError, PermissionError):
    """The licence of a model does not let anybody serve it."""


def allowed(card: Card) -> None:
    """Every model of the version may be served, the ones that feed others included.

    The licence is read twice: a mistake in it is corrected in the code, and the card is of the day before.
    """
    barred = [
        f"{name} ({part.model.license})"
        for name, part in card.parts.items()
        if not (part.model.servable and models.get(part.experiment.model.name).card.servable)
    ]
    if barred:
        raise UnservableError(f"{card.name} {card.version} cannot be served: {', '.join(barred)} is not for that")


def move(registry: Registry, space: Workspace, name: str, alias: str, version: int, reason: str, by: str) -> Entry:
    """Point an alias to a version. The champion has to be one that may be served and that repeats what it said."""
    if alias == CHAMPION:
        folder, card = registry.open(name, version)
        allowed(card)
        if changed := Loaded(RunStore(folder / "parts"), card, space).changed():
            raise UserError(
                f"{', '.join(changed)} does not repeat here what its runs said: the tables, a library or the "
                f"processor are others. It was trained with the data {card.data_version}"
            )
    return registry.write(name, "moved", version, reason, by, alias=alias)
