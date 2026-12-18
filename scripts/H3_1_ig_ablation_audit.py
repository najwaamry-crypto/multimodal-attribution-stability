from pathlib import Path
import json
import numpy as np
import pandas as pd

ROOT = Path.cwd()
OUT = ROOT / "results/h3_1_ig_ablation_v1"

SEEDS = (7, 19, 123, 2026)
MODELS = (
    "E01_fixed",
    "E02_random",
    "E08_invariant",
    "E09_invariant_matched",
    "T01_positional",
    "T02_no_position",
)
MODS = ("mri", "pet", "clinical")
REF = "mri->pet->clinical"
EPS = 1e-8

assert not OUT.exists(), "Results already exist"

frames = []

for seed in SEEDS:
    path = (
        ROOT / "results"
        / f"h2_xai_validation_seed{seed}_v1"
        / "xai_per_order.csv"
    )

    assert path.exists(), f"Missing: {path}"

    df = pd.read_csv(path)

    assert len(df) == 6 * 82 * 6
    assert set(df["seed"]) == {seed}
    assert set(df["model"]) == set(MODELS)
    assert not df.duplicated(
        ["model", "seed", "RID", "order"]
    ).any()

    frames.append(df)

data = pd.concat(frames, ignore_index=True)

assert len(data) == 11808

rows = []

for record in data.itertuples(index=False):
    ig = np.array([
        getattr(record, f"ig_signed_{m}")
        for m in MODS
    ], dtype=float)

    ablation = np.array([
        getattr(record, f"ablation_delta_{m}")
        for m in MODS
    ], dtype=float)

    assert np.isfinite(ig).all()
    assert np.isfinite(ablation).all()

    ig_abs = np.abs(ig)
    abl_abs = np.abs(ablation)

    ig_denom = float(ig_abs.sum())
    abl_denom = float(abl_abs.sum())

    valid = ig_denom > EPS and abl_denom > EPS

    if valid:
        ig_profile = ig_abs / ig_denom
        abl_profile = abl_abs / abl_denom

        top1 = int(
            ig_abs.argmax() == abl_abs.argmax()
        )

        profile_l1 = float(
            np.abs(ig_profile - abl_profile).sum()
        )
    else:
        top1 = np.nan
        profile_l1 = np.nan

    # Exclude numerically negligible modality effects
    # from the sign comparison.
    sign_mask = (
        (ig_abs > EPS) &
        (abl_abs > EPS)
    )

    sign_agreement = (
        float(np.mean(
            np.sign(ig[sign_mask]) ==
            np.sign(ablation[sign_mask])
        ))
        if sign_mask.any()
        else np.nan
    )

    rows.append({
        "model": record.model,
        "seed": int(record.seed),
        "RID": int(record.RID),
        "order": record.order,
        "target_class": int(record.target_class),
        "valid_profiles": bool(valid),
        "ig_abs_sum": ig_denom,
        "ablation_abs_sum": abl_denom,
        "top1_agreement": top1,
        "profile_L1": profile_l1,
        "signed_agreement": sign_agreement,
        "top_ig": MODS[int(ig_abs.argmax())] if valid else "",
        "top_ablation": (
            MODS[int(abl_abs.argmax())] if valid else ""
        ),
    })

audit = pd.DataFrame(rows)

assert len(audit) == 11808
assert not audit.duplicated(
    ["model", "seed", "RID", "order"]
).any()

# Primary analysis: reference modality order.
primary = audit[audit["order"] == REF].copy()

assert len(primary) == 6 * 4 * 82

per_seed = (
    primary.groupby(["model", "seed"])
    .agg(
        n_patients=("RID", "size"),
        n_valid=("valid_profiles", "sum"),
        top1_agreement=("top1_agreement", "mean"),
        profile_L1=("profile_L1", "mean"),
        signed_agreement=("signed_agreement", "mean"),
    )
    .reset_index()
)

assert len(per_seed) == 24
assert per_seed["n_patients"].eq(82).all()

summary = (
    per_seed.groupby("model")
    .agg(
        top1_mean=("top1_agreement", "mean"),
        top1_seed_sd=("top1_agreement", "std"),
        profile_L1_mean=("profile_L1", "mean"),
        profile_L1_seed_sd=("profile_L1", "std"),
        sign_mean=("signed_agreement", "mean"),
        sign_seed_sd=("signed_agreement", "std"),
        min_valid_patients=("n_valid", "min"),
    )
)

secondary = (
    audit.groupby("model")
    .agg(
        observations=("RID", "size"),
        valid_profiles=("valid_profiles", "sum"),
        top1_agreement=("top1_agreement", "mean"),
        profile_L1=("profile_L1", "mean"),
        signed_agreement=("signed_agreement", "mean"),
    )
)

OUT.mkdir(parents=True, exist_ok=False)

audit.to_csv(
    OUT / "ig_ablation_per_order.csv", index=False
)
per_seed.to_csv(
    OUT / "reference_order_per_seed.csv", index=False
)
summary.to_csv(
    OUT / "reference_order_summary.csv"
)
secondary.to_csv(
    OUT / "all_orders_secondary_summary.csv"
)

(OUT / "protocol.json").write_text(
    json.dumps({
        "experiment": "H3.1",
        "scope": "exploratory_validation_only",
        "patients": 82,
        "seeds": list(SEEDS),
        "models": list(MODELS),
        "primary_order": REF,
        "attributions": "signed IG modality sums",
        "ablation": "one modality replaced by zero",
        "target": "reference-order predicted logit",
        "importance_ranking": "absolute magnitude",
        "primary_metrics": [
            "top1_agreement",
            "profile_L1",
            "signed_agreement",
        ],
        "zero_threshold": EPS,
        "limitations": [
            "latent perturbations may be off-manifold",
            "ablation is not causal ground truth",
            "three-modality importance ranking",
            "same patients across seeds",
            "validation used for checkpoint selection",
        ],
        "new_inference": False,
        "training": False,
        "test_used": False,
    }, indent=2),
    encoding="utf-8"
)

print("=== H3.1 IG–ABLATION FAITHFULNESS AUDIT ===")
print("PRIMARY: REFERENCE ORDER")
print(summary.round(6).to_string())

print("\n=== SECONDARY: ALL ORDERS ===")
print(secondary.round(6).to_string())

print("\nH3.1 PASSED — VALIDATION ONLY")
print("No training, no inference, no test access")
print("Output:", OUT)
