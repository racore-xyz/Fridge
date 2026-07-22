"""Canonical, source-backed metadata for the two published FRIDGE checkpoints."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class ModelSpec:
    key: str
    model_id: str
    display_name: str
    technique: str
    parameter_count: int
    dtype: str
    context_length: int
    hidden_size: int
    layers: int
    attention_heads: int
    license: str | None
    model_revision: str
    description: str

    @property
    def parameters_millions(self) -> float:
        return self.parameter_count / 1_000_000


# Revisions and structural values were read from the public Hugging Face API/config.json
# on 2026-07-22. Revisions are pinned to make evaluation runs reproducible.
MODELS: dict[str, ModelSpec] = {
    "iced": ModelSpec(
        key="iced",
        model_id="loaiabdalslam/SLM-FRIDGE-ICED-0.5B-32BQWEN",
        display_name="SLM-FRIDGE-ICED-0.5B-32BQWEN",
        technique="ICED / Cross-Dimensional Manifold Projection (CDMP)",
        parameter_count=494_032_768,
        dtype="float16",
        context_length=32_768,
        hidden_size=896,
        layers=24,
        attention_heads=14,
        license="apache-2.0",
        model_revision="49ce09a7723d2fea31e5987f5101d71888f32e5f",
        description="A Qwen2-family 0.5B checkpoint infused from a 32B teacher alignment delta.",
    ),
    "qsp": ModelSpec(
        key="qsp",
        model_id="loaiabdalslam/QSP22M-FRIDGEv3",
        display_name="QSP22M-FRIDGEv3",
        technique="QSP projection + Kronecker parameterization + knowledge distillation",
        parameter_count=42_438_784,
        dtype="float32",
        context_length=131_072,
        hidden_size=128,
        layers=8,
        attention_heads=4,
        license=None,
        model_revision="bea5a0cc2c551b0f0a4351b6603af0b542a814fe",
        description="An ultra-small Qwen2 checkpoint produced by QSP and distillation.",
    ),
}


def get_model_spec(key: str) -> ModelSpec:
    """Return a model specification using a friendly error for invalid keys."""
    try:
        return MODELS[key.lower()]
    except KeyError as exc:
        choices = ", ".join(sorted(MODELS))
        raise ValueError(f"Unknown model {key!r}; choose one of: {choices}") from exc

