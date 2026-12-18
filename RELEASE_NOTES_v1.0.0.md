# Multimodal Attribution Stability v1.0.0 — Neuroinformatics Reproducibility Package

This software examines how modality order and training seed affect explanations in multimodal Alzheimer’s disease classification. It compares attribution rankings with changes in target logits after perturbing frozen modality embeddings.

## Included methods

- Fixed-order and order-randomized Mamba-2, two Deep Sets configurations and Transformers with and without positional embeddings. All use reference-order validation macro-AUC for checkpoint selection.
- Prediction evaluation, Integrated Gradients, Gradient × Input, modality ablation, progressive deletion and tie-aware ranks. Six-model comparisons use exploratory validation. Locked-test predictions cover E01, E02, E08 and E09, with attributions limited to E01 and E02.

## Installation and verification

Follow the [installation instructions](https://github.com/najwaamry-crypto/multimodal-attribution-stability/blob/v1.0.0/README.md#installation) for Python 3.12.3, CUDA-enabled PyTorch and Mamba. From the repository root, run `python -B examples/synthetic.py` and `python -B -m unittest discover -s tests -v`. The example and all five tests passed on CPU. Fresh installation, GPU execution and empirical reproduction remain unverified.

The [figure scripts](https://github.com/najwaamry-crypto/multimodal-attribution-stability/tree/v1.0.0/figures) include two diagrams and use 46 archived aggregate records for Figures 3–5. All five figures rendered on Linux. Figure 1 differed visually from the archived PDF. Rendering does not recompute the statistics.

## Scope and rights

The MIT License covers the authors’ original software. Third-party terms and [ADNI access restrictions](https://github.com/najwaamry-crypto/multimodal-attribution-stability/blob/v1.0.0/DATA_AVAILABILITY.md) apply separately. Authorized runs start with frozen MRI, FDG-PET and clinical embeddings and aligned partitions. Raw preprocessing, participant data, checkpoints and historical locks are excluded. The historical E02 trainer revision was outside the lock.

Original implementations for class recall, multiclass Brier score, ECE-10, PET-majority control, Cohen’s kappa and GI feature cancellation are unavailable. See the [reproduction guide](https://github.com/najwaamry-crypto/multimodal-attribution-stability/blob/v1.0.0/REPRODUCIBILITY.md) for execution order, historical requirements and table-reporting gaps.
