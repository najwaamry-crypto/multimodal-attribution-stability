# Data availability

The [Alzheimer’s Disease Neuroimaging Initiative (ADNI)](https://adni.loni.usc.edu/) controls access to the underlying data. Follow ADNI’s data access process and applicable agreements. Authorization to use ADNI does not supply the study-specific embeddings, partitions or checkpoints. De-identification alone does not authorize redistribution.

The MIT software license grants no access to ADNI data and no rights to restricted derivatives or trained checkpoints.

This package includes software, configuration, documentation and aggregate plotting values. Access to ADNI resources and derived study artifacts must be arranged separately through the applicable access process and study custodians. The code grants no data access. The original imaging pipelines, supervised upstream encoder, embedding extraction and split generation are outside this release.

## Authorized local inputs

Use a private working copy. These paths are relative to its root.

| Path | Contract |
|---|---|
| `data/embeddings_v1/embeddings_adni_822_v1.npz` | Frozen MRI, FDG-PET and clinical numeric arrays named `mri`, `pet`, `clinical` with shapes (822,128), (822,128), (822,32) |
| `data/embeddings_v1/embeddings_index_v1.csv` | One row per observation in exactly the array order. Required columns are `RID` (unique numeric key), `split` (train, val, test) and `diagnosis` (CN, MCI, Dementia) |
| `data/processed/embeddings_h1_normalized_v1.npz` | Prepared arrays with the same keys and alignment |

The column names describe the schema. No actual identifiers are provided. Preserve the authorized row order and historical partition assignments. The scripts use positional indexing, so matching row counts alone cannot verify alignment. Do not generate a replacement split. A separately supplied original normalized archive and aligned index can be used without repeating normalization.

## Output handling

Keep data, normalization statistics, checkpoints, participant-level tables, reference selections, local protocol files, console output and logs private. Scripts write under `data/processed/` and `results/` and may read private locks under `reports/`. Some protocols retain participant keys to verify pairing and reference consistency. Treat all generated files as restricted until reviewed. The ignore rules allow only the named release files. They do not secure a working directory or prevent forced additions. Distribute only a separately reviewed source copy.
