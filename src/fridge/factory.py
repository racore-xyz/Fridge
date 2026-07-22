"""Pipeline construction helpers."""

from __future__ import annotations

from .pipelines import IcedPipeline, QspPipeline
from .pipelines.base import HFTextGenerationPipeline


def create_pipeline(model: str, **kwargs: object) -> HFTextGenerationPipeline:
    key = model.lower()
    if key == "iced":
        return IcedPipeline(**kwargs)
    if key == "qsp":
        return QspPipeline(**kwargs)
    raise ValueError("model must be 'iced' or 'qsp'")

