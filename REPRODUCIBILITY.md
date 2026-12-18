# Reproducibility and provenance

## Environment

The pins in requirements.txt were read from the local research environment using installed distribution metadata. It used CPython 3.12.3, pip 26.3, PyTorch 2.11.0+cu128 and CUDA runtime package 12.8.90. This snapshot does not establish historical build identity. The local environment passed pip check. The synthetic checks used the installed environment. A fresh installation, GPU compatibility and numerical reproduction of the study remain unverified.

Use an isolated environment with a compatible NVIDIA driver. Several scripts require CUDA explicitly. Provision the exact PyTorch CUDA wheel and compatible Mamba build from trusted sources. The remaining pins can be installed from a local wheel directory containing all dependencies, for example with the following commands after setting WHEELHOUSE to that directory.

```bash
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install --no-index --find-links "$WHEELHOUSE" -r requirements.txt
python -m pip check
```

No wheel archive is distributed. The installed Mamba metadata lists causal-conv1d as an extra. Neither that distribution nor the top-level modules causal_conv1d_cuda and selective_scan_cuda were found by static discovery. Check the build and needed kernels on the intended system before scientific use. No replacement versions were guessed.

## Authorized training and exploratory validation

Run from the repository root (required by H2_5j and H3_1, which use Path.cwd()) with private inputs described in DATA_AVAILABILITY.md. Many files do work at import time. Execute them individually as scripts in the order below. Use standard Python with assertions enabled. Use a fresh private workspace for a new run, since scripts can reject existing outputs or resume completed files. Keep the original names and directory layout for dynamic imports and cross-checks.

| Step | Run with Python in this order | Purpose |
|---|---|---|
| 1 | `src/prepare_embeddings_h1.py` | If starting with frozen unnormalized arrays, fit feature means and population SDs on train only, flooring SD at 1e-6 |
| 2 | Each of the 16 files in `scripts/multiseed/` | Four H1 models × four seeds. Retain the validation permutation summaries for step 4 |
| 3 | `scripts/H2_2f_train_transformers.py` | T01 and T02 across four seeds |
| 4 | `scripts/H2_2n_compare_validation.py` | Re-evaluate H1 on validation, compare saved metrics, combine with Transformer probabilities |
| 5 | `scripts/H2_3f_xai_validation_seed123.py` and all three H2_3g scripts | Per-order zero-reference Integrated Gradients (IG) and single-modality ablation, cross-checked against step 4 |
| 6 | `scripts/H2_4b_common_target_seed_xai.py` | Compare six seed pairs with the true diagnostic class fixed |
| 7 | H2_5f and all three H2_5h scripts, then H2_5j | Four-reference IG and exploratory crossed bootstrap |
| 8 | H2_5l | Second reference draw for seed 123, E01/E02/T01 only |
| 9 | A5_4 and H3_1, then A5_6 | Gradient × Input (GI) displacement and IG/GI ablation agreement |
| 10 | H3_2b, then H3_2e | Progressive deletion and normalized midranks |

Short codes identify unique filename prefixes under scripts/. H2_2f and E20c supply dynamically loaded definitions. Using E20c helpers for validation does not invoke its test entry point.

Seeds are 7, 19, 123 and 2026. All trainers select by validation macro one-vs-rest AUC in MRI → PET → clinical order. Improvement tolerances are 1e-6 for H1 and 1e-10 for Transformers. E02 samples one permutation per training minibatch. Selection uses only the reference score, never the mean across six orders. The pilot JSON seed 42 is overridden by each H1 multiseed script.

For order comparisons, keep the reference prediction target fixed. Compare each of five alternative orders to the reference using probability total variation and signed profile L1 distance. IG uses 64 midpoint steps. Sum signed features within each modality before dividing by the sum of absolute modality sums. Retain each script's near-zero handling. Multi-reference IG averages signed attributions over four complete training references before normalization. The first draw uses 20261122 and the second 20261123. H2_5j independently resamples seeds and participants 10,000 times for E02–E01 and T01–E01 contrasts under both references and their interactions.

Ablation replaces one normalized embedding with zero. Deletion examines eight subsets and six rankings, using steps one and two. The rank audit uses a 1e-7 tie tolerance. All six-model analyses are exploratory validation, including the perturbation comparisons.

## Historical test and correction

The researcher reported that all four E02 checkpoint digests matched the pinned historical lock. Each checkpoint recorded reference-order selection and agreed with the current multiseed source. Selected epochs were 4 (seed 7), 6 (19), 14 (123) and 10 (2026). The trainer revision itself was outside the cryptographic lock. The historical seed-42 pilot selected the six-order mean. Reconcile this distinction in the manuscript before publication.

E20c is the unchanged historical evaluator. Its locked test covers four H1 prediction models and only E01/E02 attributions. Its analysis merged displacement scalars but omitted reference profiles required by later calculations. Do not rerun test inference to repair this join. E23b retains both reference profiles and reads saved per-order predictions and attributions without inference. It checks completeness, hashes and output collisions. Its paired bootstrap averages E02 minus E01 within participant across orders and fixed seeds, then resamples 164 participants 10,000 times with RNG seed 20261122 for percentile intervals.

Historical verification requires the private H1 frozen manifest, E21 evaluator lock, every original frozen input and the original saved tables. This includes the original E12b and E13–E15 sources named by the lock. These are historical verification inputs outside the public workflow. The E21 lock generator was not located. In an authorized archival workspace only, provide H1_FROZEN_MANIFEST_SHA256 through a private environment from the original trusted E23b pin, independently of the manifest being checked. E23b refuses an absent pin and checks it against both the E21 record and the manifest digest. Never regenerate locks or infer the trusted pin from the file being tested. Repository files alone cannot satisfy these checks.

### Required historical layout

The unchanged evaluator resolves paths relative to its own repository root. In an authorized archival copy the following locations must be preserved.

- `configs/pilot_h1_v1.json` and the two private input paths listed there.
- `results/multiseed/<folder>_seed<seed>/best_model.pt` for all 16 H1 states. Folder prefixes are `h1_e01_fixed_order`, `h1_e02_random_order`, `h1_e08_invariant` and `h1_e09_invariant_matched`.
- `reports/h1_protocol_lock/frozen_manifest_v1.json` with the original 23 verified files. The four additional frozen sources under scripts are `xai_h1_e12b.py`, `analyze_h1_e13.py`, `analyze_h1_e14_signed.py` and `analyze_h1_e15_robustness.py`.
- E20c preflight requires CUDA, the lock and the private inputs. The historical test entry point additionally checks `reports/h1_provenance_audit/E17_provenance_addendum_v1.md`. It must not be used to repair the analysis.
- E23b expects `reports/h1_protocol_lock/E21_final_evaluator_lock.json` and the existing `predictions_per_order.csv` and `xai_per_order.csv` in `results/h1_e20_final_test_v1/`. It refuses to overwrite previous summaries.

The synthetic test copies the evaluator, normalization script and configuration into an isolated temporary root. It tests the missing-lock guard and calls data and model loaders directly with generated arrays and randomly initialized states for seed 7. It does not certify the historical chain of custody or run the CUDA preflight.

## Manuscript coverage and gaps

| Item | Sources and limitations |
|---|---|
| Table 1 | Preparation checks partition sizes. Cohort summary generator missing |
| Table 2 | Multiseed trainers and H2_2f. Missing uniform parameter-count report including E01/E02 |
| Table 3 | E20c and corrected E23b. Per-seed quality and stability summaries available in code. E26 narrative report with across-seed aggregation excluded |
| Tables 4–5 | H2_3f/g and A5_4 for displacement, H2_4b for common-target stability |
| Tables 6–7 | H3_1 and A5_6 for agreement, H3_2b/e for deletion ranks |
| Figures 1–2 | Workflow and experimental design schematics in `figures/generate_figure1.py` and `figures/generate_figure2.py` |
| Figures 3–5 | Rendered by `figures/generate_result_figures.py` from the archived aggregate CSV. Calculation sources are E23b/H2_2n, H2_4b/H2_5 series and A5/H3 respectively |

Also missing are descriptive class recall, multiclass Brier score, ECE-10, PET-majority controls, chance-adjusted kappa and the seed-123 GI feature-cancellation and feature-level absolute aggregation diagnostic. The final source search did not locate complete implementations. Before submission, disclose these gaps to the editor and clarify the definitions and coverage in the manuscript. Full reproduction remains unverified. Redrawing a panel does not reproduce its upstream analysis.

## Changes relative to the 38 original files

| Original file group | Sole release edits |
|---|---|
| src/prepare_embeddings_h1.py and all 16 multiseed trainers | Replace the home-relative project root with the resolved file's parent at index 1 or 2 respectively |
| H2_3f and three H2_3g scripts, H3_2b | Remove the participant key from mismatch messages |
| H2_5f, three H2_5h scripts, H2_5j and H2_5l | Remove the console print of reference identifiers. Private protocol pairing remains intact |
| E23b | Import os, read the private manifest pin from H1_FROZEN_MANIFEST_SHA256 and reject a missing value. Retain the digest of the distributed E20c source and the original comparisons |

The other nine files are unchanged. The six new root files are documentation, draft citation metadata, environment pins and a default-deny ignore list. No model, selection, metric, resampling or split logic was edited.

## Phase 3 software checks

Added examples/synthetic.py and tests/test_synthetic.py, allowlisted those two files, completed the author names in CITATION.cff and updated README.md and this document. The original 38 publication source and configuration files remain unchanged from Phase 2B. See README.md for exact test commands. Only synthetic software behavior was evaluated.

## Figure reproduction

The three scripts and aggregate CSV match the supplied figure source archive. Documentation and dependency comments have been clarified. Run its commands from that directory in separate environments. The study requirements at the repository root are independent.

| Figure | Archived interpreter | Matplotlib | NumPy |
|---|---|---|---|
| 1 | Python 3.11 | 3.8.4 | 1.26.4 |
| 2–5 | Python 3.15 | 3.11.2 | 2.5.5 |

The figure requirements select no packages on other Python versions. All three scripts use the noninteractive Agg backend. The two diagrams require no input files. The results script reads only `figure_source_values.csv` beside the script. Its columns are figure, panel, model, metric, mean and seed_sd. Blank deviations are unavailable and must not be interpreted as zero.

| Panel | Scope and plotted quantity | Rows |
|---|---|---:|
| 3A | Locked test, four H1 models, probability TV | 4 |
| 3B | Exploratory validation, six models, probability TV | 6 |
| 4A | Validation, cross-seed signed IG displacement | 6 |
| 4B | Validation, zero and four-reference IG for E01, E02 and T01 | 6 |
| 5A | Validation, IG displacement and top-1 ablation agreement | 12 |
| 5B | Validation, top-1 ablation agreement | 6 |
| 5C | Validation, signed deletion midrank | 6 |

The integration check rendered ten outputs in a temporary directory with Python 3.12.3, Matplotlib 3.11.2 and NumPy 2.5.4. The archived interpreter environments were unavailable. At a 900-pixel comparison scale, PDFs for Figures 2–5 matched the archived PDF renderings. Figure 1 differed visually at that scale but its extracted text matched after whitespace normalization. A repeat comparison using Poppler at 900 pixels confirmed this difference. The archived Figure 1 PDF identifies Matplotlib 3.8.4 and the new PDF identifies 3.11.2. Both embed DejaVu Sans regular and bold, with different font subsets. Layout-aware extracted text matches after removing whitespace. Neither a font substitution nor a single cause has been established. Compare again in the archived environment before substituting a new Figure 1. The four PNG dimensions matched and their file bytes differed. No rendered artifacts are distributed.

The CSV was checked for unique panel/model/metric combinations, expected model coverage, numeric bounds, standard deviation availability and agreement of shared means across panels. The plots preserve the supplied values. No underlying statistical estimates were recomputed. The schematics summarize the design. Locked-test IG applies to E01 and E02 only, and the Figure 2 control labels do not supply the missing analysis scripts.
