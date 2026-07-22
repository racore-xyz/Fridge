<div align="center">

# 🧊 FRIDGE SLM Lab

**Two small-model pipelines. One reproducible interface. Zero weights in this repository.**

[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![Transformers](https://img.shields.io/badge/🤗%20Transformers-4.56%2B-FFD21E)](https://huggingface.co/docs/transformers)
[![License](https://img.shields.io/badge/Code-Apache--2.0-blue.svg)](LICENSE)
[![Weights](https://img.shields.io/badge/model%20weights-not%20included-6f42c1)](#model-weights-policy)

[ICED 0.5B](https://huggingface.co/loaiabdalslam/SLM-FRIDGE-ICED-0.5B-32BQWEN)
·
[QSP FRIDGE v3](https://huggingface.co/loaiabdalslam/QSP22M-FRIDGEv3)
·
[Benchmarks](#reported-benchmarks)
·
[Reproduce](docs/reproduction.md)

</div>

FRIDGE SLM Lab turns the two published FRIDGE checkpoints into a clean Python package and
CLI. It pins every model revision, keeps metadata inspection weight-free, gives each model an
independent generation pipeline, and emits reproducible `lm-eval-harness` commands.

> [!IMPORTANT]
> Benchmark values below are **creator-reported**, copied from the pinned Hugging Face model
> card and the two supplied benchmark figures. They were not rerun while building this repo,
> because no checkpoint weights were downloaded. Machine-readable provenance lives in
> [`reported_benchmarks.json`](src/fridge/data/reported_benchmarks.json).

## Choose your FRIDGE

| | ICED 0.5B | QSP FRIDGE v3 |
|---|---:|---:|
| Pipeline key | `iced` | `qsp` |
| Published checkpoint parameters¹ | 494.03M | 42.44M |
| Precision | FP16 | FP32 |
| Transformer layers | 24 | 8 |
| Hidden size | 896 | 128 |
| Configured context | 32,768 | 131,072 |
| Published technique | CDMP alignment-delta infusion | QSP + Kronecker + KD |
| Best fit | stronger general benchmark profile | research on ultra-small architectures |

¹ Parameter counts come from the Hugging Face Safetensors metadata at the pinned revisions.
The QSP name/card/figure describe a 22M model, while the **published dense checkpoint contains
42,438,784 stored parameters**. See [Data integrity notes](#data-integrity-notes).

## How the two workflows differ

```mermaid
flowchart LR
  subgraph ICED["Pipeline A · ICED / CDMP"]
    TB["Qwen2.5-32B Base"] --> D["Alignment delta"]
    TI["Qwen2.5-32B Instruct"] --> D
    D --> SVD["Low-rank manifold projection"]
    SB["Qwen2.5-0.5B Base"] --> INF["Projected delta infusion"]
    SVD --> INF
    INF --> I["FRIDGE ICED 0.5B"]
  end
  subgraph QSP["Pipeline B · QSP v3"]
    T["Qwen2.5-0.5B Teacher"] --> P["Statistical subspace projection"]
    P --> K["Kronecker parameterization"]
    K --> KD["Knowledge distillation"]
    KD --> Q["QSP FRIDGE v3"]
  end
```

The first path transfers an instruction-tuning delta across model dimensions. The second builds
a much narrower student, compresses its matrices using Kronecker factors, distills it, then
materializes a standard dense Qwen2 checkpoint for deployment. The supplied research prototypes
are preserved under [`research/`](research/README.md); they are references, not silently executed
by the production CLI.

## Quick start

### 1. Metadata-only inspection — no model download

```bash
python -m pip install -e .

fridge inspect --model iced
fridge inspect --model qsp
fridge benchmarks --model iced
```

Use `--offline` to print the pinned local snapshot without any network request:

```bash
fridge inspect --model qsp --offline
```

### 2. Generation — explicitly downloads the selected checkpoint

```bash
python -m pip install -e ".[inference]"

fridge generate \
  --model iced \
  --prompt "Explain why small language models matter at the edge." \
  --max-new-tokens 160
```

To guarantee that nothing is fetched from the network, add `--local-files-only`. The command will
fail cleanly if the pinned model is not already cached.

Python API:

```python
from fridge.pipelines import IcedPipeline, QspPipeline

iced = IcedPipeline(local_files_only=True)
qsp = QspPipeline(local_files_only=True)

# Loading is lazy; the next call requires the pinned checkpoint in the local cache.
text = iced.generate("Machine learning is transforming the world by")
print(text)
```

### 3. Evaluation — dry-run by default

```bash
python -m pip install -e ".[eval]"

# Prints the exact pinned lm-eval command. Does not download or execute anything.
fridge evaluate --model iced

# Executes only after the explicit --run flag.
fridge evaluate --model iced --device cuda:0 --batch-size auto --run
```

Default tasks are MMLU, ARC-Challenge, GSM8K, HellaSwag, Winogrande, and TruthfulQA MC2.
Results and samples are written under `results/<model>/` and ignored by Git.

## Reported benchmarks

### ICED 0.5B

| Benchmark | Metric / shots | Reported score |
|---|---|---:|
| MMLU | accuracy, 5-shot | **47.59** |
| ARC-Challenge | accuracy | **29.01** |
| ARC-Challenge | normalized accuracy | **32.76** |
| GSM8K | exact match, 5-shot | **35.33** |
| HellaSwag | accuracy | **40.68** |
| HellaSwag | normalized accuracy | **52.18** |
| TruthfulQA MC2 | accuracy | **39.77** |
| Winogrande | accuracy | **56.51** |
| PIQA² | accuracy | **82.10** |
| SIQA² | accuracy | **52.50** |
| CommonsenseQA² | accuracy | **73.10** |
| OpenBookQA² | accuracy | **32.00** |

The first eight rows are represented in the pinned Hub model card where available. ²These rows
are present only in the supplied benchmark figure.

![Small-language-model benchmark comparison](assets/iced-benchmark.png)

### QSP FRIDGE v3

| Benchmark | Metric / shots | Reported score |
|---|---|---:|
| MMLU | accuracy, 0-shot | **22.95** |
| ARC-Challenge | accuracy, 0-shot | **20.82** |
| ARC-Challenge | normalized accuracy, 0-shot | **25.85** |
| GSM8K | exact match, 5-shot | **0.00** |
| HellaSwag | accuracy, 0-shot | **25.76** |
| HellaSwag | normalized accuracy, 0-shot | **25.11** |
| Winogrande | accuracy, 0-shot | **48.78** |
| TruthfulQA MC2 | accuracy, 0-shot | **49.35** |

The QSP scores are transcribed from the supplied figure. The pinned QSP Hub card currently has no
structured `model-index`, so the figure is the only published source bundled here.

![Ultra-small-language-model benchmark comparison](assets/qsp-benchmark.png)

### Internal QSP pipeline metrics

The QSP model card also reports the following small-text evaluation during construction:

| Stage | Stored params (reported) | Eval loss ↓ | PPL ↓ | tok/s ↑ |
|---|---:|---:|---:|---:|
| Random-init student | 22.99M | 11.9956 | 162,034.79 | — |
| QSP projected student | 22.99M | 11.0649 | 63,887.63 | 85.79 |
| QSP + Kronecker | 270.8K | 12.7544 | 346,085.73 | 32.95 |
| Kronecker + KD | 270.8K | 2.2301 | 9.3007 | 34.37 |
| Qwen2.5-0.5B teacher | 494.03M | 2.4050 | 11.0788 | 33.01 |

These are **not directly comparable** to the public benchmark suite above: they use a small text
set from the research workflow and measure a different artifact/stage.

## Architecture and package layout

```text
fridge/
├── assets/                  benchmark figures supplied with the project
├── configs/                 pinned model/evaluation manifests
├── docs/                    architecture, provenance, and reproduction notes
├── research/                original QSP prototype scripts (reference only)
├── scripts/                 repository safety/provenance checks
├── src/fridge/
│   ├── pipelines/iced.py    dedicated ICED runtime
│   ├── pipelines/qsp.py     dedicated QSP runtime
│   ├── hub.py               metadata-only Hub client
│   ├── evaluation.py        pinned lm-eval plan builder
│   └── data/                machine-readable reported results
└── tests/                   offline unit tests
```

Read [`docs/architecture.md`](docs/architecture.md) for design details and
[`docs/reproduction.md`](docs/reproduction.md) for exact evaluation commands.

## Data integrity notes

- **Pinned revisions:** ICED `49ce09a…`; QSP `bea5a0c…`. The CLI does not silently evaluate a
  moving `main` branch.
- **QSP stored-parameter mismatch:** Hub Safetensors metadata reports **42.44M**, not 22M. The
  config has untied input/output embeddings, which explains most of the difference. “22M” is kept
  only as the published model name/claim.
- **QSP license:** the ICED card declares Apache-2.0; the current QSP card declares no license.
  This repository's Apache-2.0 license covers the code here, not third-party model weights.
- **ICED log labels:** the published log contains stale “1.5B/7B” wording, while its same log and
  the checkpoint config identify a 0.5B student and 32B teacher. Canonical tables use config/API
  values.
- **Context:** a configured maximum does not prove quality across the full window. Long-context
  behavior should be evaluated separately before deployment.

## Model weights policy

This Git repository contains **no model weights**. Weight-like extensions are ignored, and
[`scripts/verify_no_weights.py`](scripts/verify_no_weights.py) fails CI if a large binary or common
checkpoint artifact is added. Runtime downloads happen only when a user explicitly runs
`generate` or `evaluate --run` without `--local-files-only`.

## Responsible use

Both checkpoints are research artifacts. Benchmark strength does not establish factuality,
safety, multilingual quality, or production fitness. Validate outputs for your domain, keep a
human in the loop for high-impact uses, and preserve the original model-card/license terms.

## Citation

If this framework is useful, cite the model author and the exact Hugging Face checkpoint revision.
A ready-to-edit template is included in [`CITATION.cff`](CITATION.cff).

## License

Framework code: [Apache License 2.0](LICENSE). Model weights remain governed by their respective
Hugging Face repositories and metadata.

