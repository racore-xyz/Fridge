"""Read the immutable, creator-reported benchmark snapshots bundled with the repo."""

from __future__ import annotations

import json
from importlib.resources import files
from typing import Any


def load_reported_benchmarks() -> dict[str, Any]:
    path = files("fridge.data").joinpath("reported_benchmarks.json")
    return json.loads(path.read_text(encoding="utf-8"))


def model_benchmarks(model: str) -> dict[str, Any]:
    payload = load_reported_benchmarks()
    try:
        return payload["models"][model.lower()]
    except KeyError as exc:
        raise ValueError("model must be 'iced' or 'qsp'") from exc

