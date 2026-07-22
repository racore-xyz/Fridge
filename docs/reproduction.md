# Evaluation reproduction

This document reproduces public benchmark evaluation, not the original model-creation run.
Running it downloads the selected published checkpoint and benchmark datasets.

## Environment

```bash
python -m venv .venv
source .venv/bin/activate  # Windows PowerShell: .venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -e ".[eval]"
```

Record `python --version`, accelerator/driver details, installed package versions, and the command
printed by the dry-run in every report.

## Pinned plans

```bash
fridge evaluate --model iced
fridge evaluate --model qsp
```

The default suite is:

```text
mmlu,arc_challenge,gsm8k,hellaswag,winogrande,truthfulqa_mc2
```

Run on GPU:

```bash
fridge evaluate --model iced --device cuda:0 --batch-size auto --run
fridge evaluate --model qsp --device cuda:0 --batch-size auto --run
```

Override tasks only when you record the change:

```bash
fridge evaluate --model iced \
  --tasks mmlu,arc_challenge,gsm8k,hellaswag,winogrande,truthfulqa_mc2,piqa \
  --run
```

## Comparability checklist

- Keep the pinned model revision.
- Match shot count and metric (`acc` versus `acc_norm`) before comparing to the README.
- Record the evaluation-harness version and task revision.
- Do not mix the QSP small-text perplexity figures with benchmark accuracy.
- Retain `--log_samples` output for auditability, while checking it for sensitive data before
  publishing.
- Report failures and missing task results; do not replace them with zeros unless zero is the
  actual measured score.

## Long-context validation

The QSP config advertises 131,072 positions. Validate usable context separately with a controlled
retrieval test across increasing sequence lengths and report memory, latency, and accuracy. A
config value alone is not a long-context benchmark.

