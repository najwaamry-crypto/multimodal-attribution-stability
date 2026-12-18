# Multimodal attribution stability v1.0.0

Proposed first release for the Neuroinformatics manuscript. Pending author approval. The annotated tag should point to the reviewed documentation commit. Verify the target with `git rev-parse 'v1.0.0^{commit}'` after tagging.

This package supports comparison of attribution stability across modality orders and training seeds, and agreement with latent-space perturbations across six fusion configurations. Six-model comparisons are exploratory. Locked-test prediction analyses cover four models and locked-test attribution analyses cover E01 and E02.

Follow the [installation and CPU checks](README.md#installation) with Python 3.12.3, the pinned CUDA PyTorch build and Mamba. Five synthetic tests and the example passed on CPU. GPU execution and empirical results were not verified. [Rendering](figures/README.md) uses separate environments and archived aggregates. Figure 1 can differ visually across environments.

Authorized research runs require frozen embeddings, aligned partitions and compatible GPU software. Historical verification also needs private artifacts and locks. Raw preprocessing, cohort and some table reporting, recall, Brier score, ECE-10, PET-majority, kappa and GI cancellation analyses are incomplete or absent. See [provenance](REPRODUCIBILITY.md) and [access restrictions](DATA_AVAILABILITY.md). No license has been approved.
