# Research references

This directory preserves the two Python prototypes supplied with the project:

- `qsp_magic_calibration_reference.py`: active-subspace extraction, variance calibration, and
  logit-temperature calibration.
- `qsp_kronecker_distillation_reference.py`: Kronecker embeddings/linears and micro-distillation.

They are intentionally not imported by `src/fridge` and are not production entry points. Both
scripts load teacher checkpoints when executed, write outputs, and evaluate on short text lists.
The second prototype distills on the same text list used for its perplexity calculation, so that
PPL is a calibration-set metric and should not be described as held-out generalization.

The published QSP production log shows a later eight-layer workflow with up to 4,000 distillation
steps; these supplied prototypes default to four layers and 40 steps. They are useful historical
references, not exact source snapshots for the current published checkpoint.

The ICED/CDMP production implementation was not among the supplied scripts. Its mathematical
workflow is documented from the pinned model card in `docs/architecture.md`; this repository does
not claim bit-for-bit training reproducibility without that source.

