"""Reproducible lm-evaluation-harness command construction."""

from __future__ import annotations

import subprocess
from dataclasses import dataclass
from pathlib import Path

from .registry import ModelSpec

DEFAULT_TASKS = (
    "mmlu",
    "arc_challenge",
    "gsm8k",
    "hellaswag",
    "winogrande",
    "truthfulqa_mc2",
)


@dataclass(frozen=True, slots=True)
class EvalPlan:
    command: tuple[str, ...]
    output_path: Path


def build_lm_eval_plan(
    spec: ModelSpec,
    *,
    tasks: tuple[str, ...] = DEFAULT_TASKS,
    device: str = "cuda:0",
    batch_size: str = "auto",
    output_dir: Path = Path("results"),
) -> EvalPlan:
    output = output_dir / spec.key
    model_args = (
        f"pretrained={spec.model_id},revision={spec.model_revision},"
        "trust_remote_code=False"
    )
    command = (
        "lm_eval",
        "--model",
        "hf",
        "--model_args",
        model_args,
        "--tasks",
        ",".join(tasks),
        "--device",
        device,
        "--batch_size",
        batch_size,
        "--output_path",
        str(output),
        "--log_samples",
    )
    return EvalPlan(command=command, output_path=output)


def run_eval(plan: EvalPlan) -> int:
    plan.output_path.mkdir(parents=True, exist_ok=True)
    completed = subprocess.run(plan.command, check=False)  # noqa: S603
    return completed.returncode
