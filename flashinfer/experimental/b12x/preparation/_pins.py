"""Selection pins: replay recorded kernel choices instead of racing.

A kernel source change alters a component's candidate-program identity, so the
selection cache misses and the next preparation re-races every query. Timing
noise can then pick other split-K or tile choices, which changes rounding even
when no candidate's arithmetic changed. A pin file carries the winners of an
earlier preparation across such a revision.

``B12X_SELECTION_PINS`` names a JSON file::

    {"version": 1,
     "pins": [{"component": "gemm.blockscaled_precision",
               "query": {...encoded query...},
               "assignment": {...candidate assignment...}}, ...]}

A component opts in by passing ``pinned_override(contract, query)`` as its plan's
override (the blockscaled GEMM does): the contract validates the decoded config and
the session treats it as an override, so it skips the race. Pins live outside the
shared preparation modules' import graph on purpose: importing this module from a
component changes only that component's program identity. A query of a pinned
component without a pin still races, unless ``B12X_SELECTION_PINS_STRICT=1``, which
raises so that a replayed export cannot silently diverge from the recording.
"""

from __future__ import annotations

import json
import os
import threading

from .types import FrozenMapping

PIN_ENV = "B12X_SELECTION_PINS"
STRICT_ENV = "B12X_SELECTION_PINS_STRICT"

_lock = threading.Lock()
_loaded: tuple[str | None, dict | None] = (None, None)


def _key(component: str, query) -> str:
    if isinstance(query, FrozenMapping):
        query = query.to_dict()
    return component + "|" + json.dumps(
        query, sort_keys=True, separators=(",", ":"), allow_nan=False
    )


def load_pins(path: str) -> dict:
    """Parse a pin file into {component|query: assignment}; conflicting duplicates raise."""
    with open(path, encoding="utf-8") as handle:
        document = json.load(handle)
    if not isinstance(document, dict) or document.get("version") != 1:
        raise ValueError(f"{path}: selection pins require version 1")
    table: dict[str, dict] = {}
    components = set()
    for entry in document.get("pins", ()):
        key = _key(entry["component"], entry["query"])
        assignment = entry["assignment"]
        if not isinstance(assignment, dict):
            raise ValueError(f"{path}: pin assignment must be an object")
        previous = table.setdefault(key, assignment)
        if previous != assignment:
            raise ValueError(f"{path}: conflicting pins for {key}")
        components.add(entry["component"])
    return {"table": table, "components": frozenset(components)}


def _pins() -> dict | None:
    global _loaded
    path = os.environ.get(PIN_ENV) or None
    with _lock:
        if _loaded[0] != path:
            _loaded = (path, None if path is None else load_pins(path))
        return _loaded[1]


def pinned_assignment(component: str, encoded_query) -> FrozenMapping | None:
    """The recorded assignment for this query, or None when it is not pinned."""
    pins = _pins()
    if pins is None or component not in pins["components"]:
        return None
    assignment = pins["table"].get(_key(component, encoded_query))
    if assignment is None:
        if os.environ.get(STRICT_ENV) == "1":
            raise ValueError(
                f"{PIN_ENV}: no pin for {component} query {_key(component, encoded_query)}"
            )
        return None
    return FrozenMapping(assignment)


def pinned_override(contract, query):
    """The decoded config pinned for this declaration, or None (for a component's ``plan``)."""
    assignment = pinned_assignment(
        contract.component_id, FrozenMapping(contract.encode_query(query))
    )
    if assignment is None:
        return None
    if contract.materialize is not None:
        raise ValueError(f"{PIN_ENV}: {contract.component_id} pins need a device to materialize")
    return contract.decode_config(assignment)
