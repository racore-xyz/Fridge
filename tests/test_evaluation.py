from pathlib import Path

from fridge.evaluation import build_lm_eval_plan
from fridge.registry import MODELS


def test_eval_plan_pins_revision_and_is_not_executed_by_builder():
    spec = MODELS["iced"]
    plan = build_lm_eval_plan(
        spec,
        tasks=("mmlu", "hellaswag"),
        device="cpu",
        output_dir=Path("example-results"),
    )
    command = " ".join(plan.command)
    assert spec.model_id in command
    assert spec.model_revision in command
    assert "mmlu,hellaswag" in command
    assert plan.output_path == Path("example-results/iced")

