from pathlib import Path
import json
import itertools
import numpy as np
import pandas as pd

ROOT = Path.cwd()
OUT = ROOT / "results/h2_5j_four_seed_analysis_v1"

SEEDS = (7, 19, 123, 2026)
MODELS = (
    "E01_fixed",
    "E02_random",
    "E08_invariant",
    "E09_invariant_matched",
    "T01_positional",
    "T02_no_position",
)

REF = "mri->pet->clinical"
ORDERS = {
    "->".join(p)
    for p in itertools.permutations(
        ("mri", "pet", "clinical")
    )
}

assert not OUT.exists(), "Output exists; refusing overwrite"

frames = []
reference_rids = None

for seed in SEEDS:
    folder = (
        ROOT / "results/h2_5f_multireference_seed123_v1"
        if seed == 123
        else ROOT / f"results/h2_5h_multireference_seed{seed}_v1"
    )

    protocol = json.loads(
        (folder / "protocol.json").read_text()
    )

    assert protocol["seed"] == seed
    assert protocol["steps"] == 64
    assert protocol["target"] == "reference_order_predicted_class"

    current_refs = protocol["reference_rids"]

    if reference_rids is None:
        reference_rids = current_refs
    else:
        assert current_refs == reference_rids, (
            "Reference patients differ between seeds"
        )

    for model in MODELS:
        df = pd.read_csv(
            folder / f"{model}_per_order.csv"
        )

        assert len(df) == 492
        assert set(df["seed"]) == {seed}
        assert set(df["model"]) == {model}
        assert set(df["order"]) == ORDERS
        assert df["RID"].nunique() == 82
        assert not df.duplicated(["RID", "order"]).any()

        assert np.isfinite(
            df[["zero_L1", "multi_L1"]].to_numpy()
        ).all()

        frames.append(df)

data = pd.concat(frames, ignore_index=True)

assert len(data) == 4 * 6 * 82 * 6
assert not data.duplicated(
    ["seed", "model", "RID", "order"]
).any()

# Average the five non-reference permutations
# within each patient/model/seed.
alt = data[data["order"] != REF].copy()

patient = (
    alt.groupby(["seed", "RID", "model"])[
        ["zero_L1", "multi_L1"]
    ]
    .mean()
    .reset_index()
)

assert len(patient) == 4 * 82 * 6

rids = sorted(patient["RID"].unique())
assert len(rids) == 82

for seed in SEEDS:
    for model in MODELS:
        subset = patient[
            (patient["seed"] == seed) &
            (patient["model"] == model)
        ]
        assert set(subset["RID"]) == set(rids)

# Four-seed descriptive summaries.
per_seed = (
    patient.groupby(["model", "seed"])[
        ["zero_L1", "multi_L1"]
    ]
    .mean()
    .reset_index()
)

summary = (
    per_seed.groupby("model")
    .agg(
        zero_mean=("zero_L1", "mean"),
        zero_seed_sd=("zero_L1", "std"),
        multi_mean=("multi_L1", "mean"),
        multi_seed_sd=("multi_L1", "std"),
    )
)

summary["multi_minus_zero"] = (
    summary["multi_mean"] - summary["zero_mean"]
)

# Pair models on exactly the same seed and RID.
zero = patient.pivot(
    index=["seed", "RID"],
    columns="model",
    values="zero_L1"
).sort_index()

multi = patient.pivot(
    index=["seed", "RID"],
    columns="model",
    values="multi_L1"
).sort_index()

assert zero.shape == (328, 6)
assert multi.shape == (328, 6)
assert not zero.isna().any().any()
assert not multi.isna().any().any()

contrasts = pd.DataFrame(index=zero.index)

contrasts["E02_minus_E01_zero"] = (
    zero["E02_random"] - zero["E01_fixed"]
)
contrasts["E02_minus_E01_multi"] = (
    multi["E02_random"] - multi["E01_fixed"]
)
contrasts["E02_E01_baseline_interaction"] = (
    contrasts["E02_minus_E01_multi"]
    - contrasts["E02_minus_E01_zero"]
)

contrasts["T01_minus_E01_zero"] = (
    zero["T01_positional"] - zero["E01_fixed"]
)
contrasts["T01_minus_E01_multi"] = (
    multi["T01_positional"] - multi["E01_fixed"]
)
contrasts["T01_E01_baseline_interaction"] = (
    contrasts["T01_minus_E01_multi"]
    - contrasts["T01_minus_E01_zero"]
)

seed_contrasts = contrasts.groupby(level="seed").mean()

# Exploratory crossed bootstrap:
# resample seeds and patients independently.
# All contrasts share identical resampling indices.
B = 10000
rng = np.random.default_rng(20261122)

seed_draws = rng.integers(0, 4, size=(B, 4))
patient_draws = rng.integers(0, 82, size=(B, 82))

rows = []

for name in contrasts.columns:
    arr = (
        contrasts[name]
        .unstack("RID")
        .loc[list(SEEDS), rids]
        .to_numpy()
    )

    assert arr.shape == (4, 82)
    assert np.isfinite(arr).all()

    bootstrap = np.empty(B)

    for b in range(B):
        bootstrap[b] = arr[
            np.ix_(seed_draws[b], patient_draws[b])
        ].mean()

    lo, hi = np.quantile(
        bootstrap, [0.025, 0.975]
    )

    rows.append({
        "contrast": name,
        "mean_difference": float(arr.mean()),
        "ci95_low_exploratory": float(lo),
        "ci95_high_exploratory": float(hi),
        "seed_n": 4,
        "patient_n": 82,
        "bootstrap_n": B,
        "seed_means_all_negative": bool(
            (arr.mean(axis=1) < 0).all()
        ),
    })

bootstrap_summary = pd.DataFrame(rows)

# Numerical invariance should persist under both baselines.
for model in (
    "E08_invariant",
    "E09_invariant_matched",
    "T02_no_position"
):
    subset = patient[patient["model"] == model]
    assert subset["zero_L1"].max() < 1e-4
    assert subset["multi_L1"].max() < 1e-4

OUT.mkdir(parents=True, exist_ok=False)

patient.to_csv(
    OUT / "patient_level_means.csv", index=False
)
per_seed.to_csv(
    OUT / "per_seed_model_means.csv", index=False
)
summary.to_csv(
    OUT / "four_seed_model_summary.csv"
)
seed_contrasts.to_csv(
    OUT / "paired_contrasts_by_seed.csv"
)
bootstrap_summary.to_csv(
    OUT / "exploratory_crossed_bootstrap.csv",
    index=False
)

(OUT / "analysis_scope.json").write_text(
    json.dumps({
        "experiment": "H2.5j",
        "scope": "exploratory_validation_only",
        "seeds": list(SEEDS),
        "patients": 82,
        "train_reference_rids": reference_rids,
        "bootstrap": "crossed_seed_patient_resampling",
        "bootstrap_repetitions": B,
        "caution": (
            "Only four seeds; confidence intervals "
            "are exploratory and do not establish "
            "population-level superiority."
        ),
        "training_performed": False,
        "test_used": False,
    }, indent=2)
)

print("=== H2.5j FOUR-SEED MODEL SUMMARY ===")
print(summary.round(6).to_string())

print("\n=== PAIRED CONTRASTS BY SEED ===")
print(seed_contrasts.round(6).to_string())

print("\n=== EXPLORATORY CROSSED BOOTSTRAP ===")
print(
    bootstrap_summary.round(6).to_string(
        index=False
    )
)

print("\nH2.5j PASSED — VALIDATION ONLY")
print("Output:", OUT)
