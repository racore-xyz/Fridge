"""Pipeline for the published QSP FRIDGE v3 checkpoint."""

from fridge.registry import MODELS

from .base import HFTextGenerationPipeline


class QspPipeline(HFTextGenerationPipeline):
    spec = MODELS["qsp"]

