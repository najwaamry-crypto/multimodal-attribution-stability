# Attribution Stability and Latent-Space Perturbation Agreement in Multimodal Alzheimer's Disease Classification

Research software for a manuscript in preparation for *Neuroinformatics*. **Software version v1.0.0.** **Reproducibility starts from frozen MRI, FDG-PET and clinical embeddings.** The repository includes aggregate figure values. It contains no participant records or trained models.

Similar predictions can conceal different explanations. This study evaluates existing fusion architectures and asks three questions.

- **Within-checkpoint stability.** With weights and target fixed, how much do predictions and signed modality attributions change across the six input orders?
- **Cross-seed reproducibility.** How closely do attribution profiles agree across independently trained checkpoints for a common target?
- **Latent-space perturbation agreement.** Do attribution rankings agree with target-logit changes after zeroing individual embeddings or progressively deleting modalities?

These comparisons establish neither causal faithfulness nor clinical validity. The package introduces no new Mamba architecture.

## Study design

The study used 822 ADNI participants and training seeds 7, 19, 123 and 2026. Reproduction begins after image acquisition, preprocessing and feature extraction.

| Partition | Participants | Scope |
|---|---:|---|
| Training | 576 | Normalization fit, supervised fusion training and IG reference sampling |
| Exploratory validation | 82 | Checkpoint selection and six-model comparisons |
| Locked test | 164 | Predictions for E01, E02, E08 and E09. Attribution for E01 and E02 only |

E01 and E02 use Mamba-2 with fixed modality order and modality order randomized per minibatch, respectively. E08 and E09 are Deep Sets and parameter-matched Deep Sets with order-invariant averaging at widths 128 and 273. T01 and T02 use a Transformer with and without learned position embeddings. All six multiseed implementations select by **reference-order validation macro-AUC**. The researcher verified this criterion for all four E02 checkpoints. The historical seed-42 pilot used six-order mean AUC and is excluded.

## Repository map

- `configs/` provides the shared pilot template. The multiseed trainers override its seed.
- `src/` prepares frozen embeddings. `scripts/multiseed/` contains H1 trainers and `scripts/` contains Transformer training, evaluation, attribution and perturbation analyses.
- `examples/` and `tests/` use synthetic inputs. `figures/` contains standalone renderers and aggregate values.

## Installation

Run commands from the directory containing this README. Use Python 3.12 (tested with 3.12.3). The [environment pins](requirements.txt) describe the local environment, including CUDA 12.8 PyTorch and Mamba. Even the CPU checks import Mamba because the historical evaluator imports it at module scope. A GPU is required for the study workflow.

For an offline installation, set `WHEELHOUSE` to an existing trusted directory with compatible wheels for all pins and their dependencies, including `torch==2.11.0+cu128`. Wheels are not bundled. Skip environment creation if you already have the matching installation.

```bash
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install --no-index --find-links "${WHEELHOUSE:?Set WHEELHOUSE to the wheel directory}" -r requirements.txt
python -m pip check
```

## Try the synthetic example and tests

These commands need no research inputs. They use CPU tensors and temporary synthetic files. Leave Python assertions enabled.

```bash
CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 python -B examples/synthetic.py
CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 python -B -m unittest discover -s tests -v
```

The example uses a linear score on three small tensors. Signed Integrated Gradients (IG) and single-modality zero-ablation effects should both be 3, −2 and 1 in MRI, FDG-PET and clinical order. The expected completeness error is zero. Both deletion midranks are 0.6. These numbers describe the toy function only.

**Tested locally** with the existing environment on CPU. Five tests cover dynamic source targets, all six orders, invariant fusion and the position-free Transformer, train-only normalization, evaluator path and model-state loading, IG, Gradient × Input, ablation, deletion scores and tie-aware ranks. The evaluator test uses temporary files and untrained states. It checks rejection of an absent lock.

**Unverified** in this validation round are a fresh installation, CUDA kernels, Mamba forward execution, training, the historical private lock and checkpoint contents, end-to-end postprocessing, and numerical reproduction of manuscript results.

## Authorized research workflow

Review [Data availability](DATA_AVAILABILITY.md) before providing any local inputs. Work in a private copy. For frozen unnormalized arrays and an aligned index, start with `python src/prepare_embeddings_h1.py`. Skip that step if the original normalized archive is already available. Follow the [execution sequence and historical prerequisites](REPRODUCIBILITY.md) for all subsequent steps. Run scripts from the repository root because H2_5j and H3_1 resolve paths from the working directory. Several scripts start computation at import time.

The historical test evaluator is preserved for provenance. Its original analysis join is incomplete. E23b corrects that join from existing private tables without new inference. The distributed source alone cannot reproduce the locked workflow.

## Redraw manuscript Figures 1–5

Follow the [figure instructions](figures/README.md) from inside `figures/`. Use the separate [figure requirements](figures/requirements.txt) for each rendering environment. The supplied dependency markers select Python 3.11 for Figure 1 and Python 3.15 for Figures 2–5. They select no packages under the study environment's Python 3.12.

Figures 1 and 2 are self-contained diagrams. Figures 3–5 use [46 archived aggregate values](figures/figure_source_values.csv) and do not require access to study inputs. Only Figure 3A uses locked-test values. Figure 3B and Figures 4–5 use exploratory validation values. Rendering writes to the ignored `figures/figures/` directory and replaces matching outputs. See [rendering checks](REPRODUCIBILITY.md#figure-reproduction) for the tested environment.

## Missing release material

- Table 1 cohort summary generator and a unified Table 2 parameter-count report.
- Table 3 across-seed reporting script, class recall, multiclass Brier score and ECE-10.
- PET-majority controls, Cohen’s kappa and the seed-123 GI cancellation and feature-level absolute aggregation diagnostic.

## Citation and rights

See [CITATION.cff](CITATION.cff) for the manuscript title and authors. Cite software version v1.0.0 or the exact commit used. See the [release notes](RELEASE_NOTES_v1.0.0.md).

The [MIT License](LICENSE) covers the authors’ original software and accompanying documentation. It grants no rights to ADNI data, restricted derived artifacts, model checkpoints or third-party materials. Dependencies retain their own licenses. See [data restrictions](DATA_AVAILABILITY.md).
