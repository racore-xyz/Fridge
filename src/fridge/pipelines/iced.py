"""Pipeline for the published FRIDGE ICED 0.5B checkpoint."""

from fridge.registry import MODELS

from .base import HFTextGenerationPipeline


class IcedPipeline(HFTextGenerationPipeline):
    spec = MODELS["iced"]

