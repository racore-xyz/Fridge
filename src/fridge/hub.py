"""Small Hugging Face metadata client that never downloads model weights."""

from __future__ import annotations

import json
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from .registry import ModelSpec


class HubMetadataError(RuntimeError):
    """Raised when public model metadata cannot be fetched or validated."""


def fetch_model_metadata(spec: ModelSpec, timeout: float = 15.0) -> dict[str, Any]:
    """Fetch only the Hub JSON API document; checkpoint files are never requested."""
    url = f"https://huggingface.co/api/models/{spec.model_id}?revision={spec.model_revision}"
    request = Request(url, headers={"User-Agent": "fridge-slm/0.1 metadata-only"})
    try:
        with urlopen(request, timeout=timeout) as response:  # noqa: S310 - fixed HTTPS host
            return json.load(response)
    except (HTTPError, URLError, TimeoutError, json.JSONDecodeError) as exc:
        raise HubMetadataError(f"Could not read metadata for {spec.model_id}: {exc}") from exc


def summarize_metadata(spec: ModelSpec, payload: dict[str, Any]) -> dict[str, Any]:
    safetensors = payload.get("safetensors") or {}
    return {
        "key": spec.key,
        "model_id": payload.get("id", spec.model_id),
        "requested_revision": spec.model_revision,
        "remote_revision": payload.get("sha"),
        "last_modified": payload.get("lastModified"),
        "pipeline_tag": payload.get("pipeline_tag"),
        "library_name": payload.get("library_name"),
        "downloads": payload.get("downloads"),
        "likes": payload.get("likes"),
        "gated": payload.get("gated", False),
        "parameter_count": safetensors.get("total", spec.parameter_count),
        "files": [item.get("rfilename") for item in payload.get("siblings", [])],
    }

