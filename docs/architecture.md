# Architecture

FRIDGE SLM Lab deliberately separates three concerns: immutable model identity, runtime loading,
and evaluation. This prevents an evaluation command from drifting to a newer checkpoint or a
metadata command from unexpectedly downloading gigabytes of weights.

## Runtime lifecycle

1. `registry.py` resolves `iced` or `qsp` to a pinned model ID, revision, dtype, and architecture.
2. Constructing a pipeline has no side effects.
3. `load()` imports the optional ML stack and loads the exact revision. `local_files_only=True`
   turns any missing cache entry into an error instead of a network fetch.
4. `generate()` uses the bundled chat template when present, otherwise it treats the prompt as
   plain completion text.
5. `evaluation.py` builds a transparent `lm_eval` command. Execution requires an explicit `--run`.

## Pipeline A: ICED

The model card describes Cross-Dimensional Manifold Projection (CDMP):

1. form the teacher instruction-alignment delta,
   `ΔW_high = W_teacher_instruct - W_teacher_base`;
2. retain a low-rank SVD representation;
3. project the left and right singular manifolds into student dimensions;
4. infuse the projected delta into the 0.5B base model using coefficient `α`.

The published artifact is a standard `Qwen2ForCausalLM` checkpoint, so deployment requires no
custom model class.

## Pipeline B: QSP

The QSP card and prototype describe four stages:

1. construct a narrow Qwen2 student;
2. map student layers across the teacher depth and project teacher tensors into the student
   statistical subspace;
3. represent selected matrices as sums of Kronecker products;
4. distill against teacher logits, then densify for standard Transformers deployment.

The published artifact is also a standard `Qwen2ForCausalLM` checkpoint. Its dense, untied
embedding/output matrices are why the Hub reports more stored parameters than the 22M name.

## Deliberate boundaries

The production package serves and evaluates published artifacts. It does not claim bit-for-bit
reproduction of the unpublished ICED training program. The original supplied QSP prototypes are
kept in `research/` for study, with their claims and evaluation leakage risks documented rather
than hidden behind the stable CLI.

