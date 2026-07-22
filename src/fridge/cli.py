"""Command-line interface for both FRIDGE pipelines."""

from __future__ import annotations

import argparse
import json
import shlex
import sys
from pathlib import Path

from .benchmarks import model_benchmarks
from .evaluation import DEFAULT_TASKS, build_lm_eval_plan, run_eval
from .factory import create_pipeline
from .hub import fetch_model_metadata, summarize_metadata
from .pipelines.base import GenerationOptions
from .registry import MODELS, get_model_spec


def _model_argument(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--model", choices=sorted(MODELS), required=True)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="fridge",
        description="Run, inspect, or evaluate the two published FRIDGE checkpoints.",
    )
    parser.add_argument("--version", action="version", version="fridge-slm 0.1.0")
    commands = parser.add_subparsers(dest="command", required=True)

    inspect_parser = commands.add_parser(
        "inspect", help="Fetch Hub metadata only; never download checkpoint weights."
    )
    _model_argument(inspect_parser)
    inspect_parser.add_argument("--offline", action="store_true")

    bench_parser = commands.add_parser("benchmarks", help="Print bundled reported results.")
    _model_argument(bench_parser)

    generate_parser = commands.add_parser("generate", help="Generate text with a pinned model.")
    _model_argument(generate_parser)
    generate_parser.add_argument("--prompt", required=True)
    generate_parser.add_argument("--system")
    generate_parser.add_argument("--max-new-tokens", type=int, default=128)
    generate_parser.add_argument("--temperature", type=float, default=0.7)
    generate_parser.add_argument("--top-p", type=float, default=0.9)
    generate_parser.add_argument("--greedy", action="store_true")
    generate_parser.add_argument("--seed", type=int, default=42)
    generate_parser.add_argument("--device-map", default="auto")
    generate_parser.add_argument(
        "--local-files-only",
        action="store_true",
        help="Fail instead of downloading missing model files.",
    )

    eval_parser = commands.add_parser("evaluate", help="Plan or run lm-eval-harness.")
    _model_argument(eval_parser)
    eval_parser.add_argument("--tasks", default=",".join(DEFAULT_TASKS))
    eval_parser.add_argument("--device", default="cuda:0")
    eval_parser.add_argument("--batch-size", default="auto")
    eval_parser.add_argument("--output-dir", type=Path, default=Path("results"))
    eval_parser.add_argument("--run", action="store_true", help="Execute; default is dry-run.")
    return parser


def command_inspect(args: argparse.Namespace) -> int:
    spec = get_model_spec(args.model)
    if args.offline:
        payload = {
            "key": spec.key,
            "model_id": spec.model_id,
            "revision": spec.model_revision,
            "parameter_count": spec.parameter_count,
            "dtype": spec.dtype,
            "context_length": spec.context_length,
            "hidden_size": spec.hidden_size,
            "layers": spec.layers,
            "attention_heads": spec.attention_heads,
            "license": spec.license,
        }
    else:
        payload = summarize_metadata(spec, fetch_model_metadata(spec))
    print(json.dumps(payload, indent=2, ensure_ascii=False))
    return 0


def command_benchmarks(args: argparse.Namespace) -> int:
    print(json.dumps(model_benchmarks(args.model), indent=2, ensure_ascii=False))
    return 0


def command_generate(args: argparse.Namespace) -> int:
    pipeline = create_pipeline(
        args.model,
        device_map=args.device_map,
        local_files_only=args.local_files_only,
    )
    options = GenerationOptions(
        max_new_tokens=args.max_new_tokens,
        temperature=args.temperature,
        top_p=args.top_p,
        do_sample=not args.greedy,
        seed=args.seed,
    )
    print(pipeline.generate(args.prompt, system=args.system, options=options))
    return 0


def command_evaluate(args: argparse.Namespace) -> int:
    spec = get_model_spec(args.model)
    tasks = tuple(item.strip() for item in args.tasks.split(",") if item.strip())
    plan = build_lm_eval_plan(
        spec,
        tasks=tasks,
        device=args.device,
        batch_size=args.batch_size,
        output_dir=args.output_dir,
    )
    print(shlex.join(plan.command))
    if not args.run:
        print("Dry-run only. Add --run to execute and download the selected checkpoint.")
        return 0
    return run_eval(plan)


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    handlers = {
        "inspect": command_inspect,
        "benchmarks": command_benchmarks,
        "generate": command_generate,
        "evaluate": command_evaluate,
    }
    try:
        return handlers[args.command](args)
    except (RuntimeError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())

