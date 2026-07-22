import pytest

from fridge.registry import MODELS, get_model_spec


def test_registry_contains_two_pinned_models():
    assert set(MODELS) == {"iced", "qsp"}
    assert all(len(spec.model_revision) == 40 for spec in MODELS.values())


def test_parameter_counts_are_published_checkpoint_counts():
    assert MODELS["iced"].parameter_count == 494_032_768
    assert MODELS["qsp"].parameter_count == 42_438_784


def test_invalid_key_has_friendly_error():
    with pytest.raises(ValueError, match="choose one of"):
        get_model_spec("unknown")

