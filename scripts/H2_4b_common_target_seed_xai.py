import importlib.util
import itertools
import json
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
CFG = ROOT / "configs/pilot_h1_v1.json"
OUT = ROOT / "results/h2_xai_common_target_v1"

SEEDS = (7, 19, 123, 2026)
MODS = ("mri", "pet", "clinical")
STEPS = 64
EPS = 1e-8

MODELS = (
    "E01_fixed",
    "E02_random",
    "E08_invariant",
    "E09_invariant_matched",
    "T01_positional",
    "T02_no_position",
)


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(
        name, path
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def load_trained_model(name, seed, cfg, h1, h2, device):
    if name.startswith("T"):
        model = h2.TransformerFusion(
            positional=(name == "T01_positional")
        ).to(device)

        checkpoint_path = (
            ROOT / "results/h2_transformer_validation_v1"
            / f"{name}_seed{seed}.pt"
        )

        checkpoint = torch.load(
            checkpoint_path,
            map_location="cpu",
            weights_only=True,
        )
        assert int(checkpoint["seed"]) == seed

        model.load_state_dict(
            checkpoint["model_state_dict"],
            strict=True,
        )
        return model.eval()

    return h1.load_model(name, seed, cfg, device)


def main():
    assert not OUT.exists(), (
        "Output already exists; refusing to overwrite"
    )

    h1 = load_module(
        "h1_e20c_common_target",
        ROOT / "scripts/E20c_h1_final_evaluator.py",
    )
    h2 = load_module(
        "h2_transformer_common_target",
        ROOT / "scripts/H2_2f_train_transformers.py",
    )

    cfg = json.loads(CFG.read_text())
    index = h1.get_index(cfg)

    val_ids = np.where(
        index["split"].to_numpy() == "val"
    )[0]

    assert len(val_ids) == 82

    validation = index.iloc[val_ids].copy()
    assert validation["RID"].is_unique

    y = validation["diagnosis"].map(
        h1.LABEL_MAP
    ).to_numpy(dtype=int)

    assert set(y) == {0, 1, 2}

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    x = h1.tensor_features(cfg, val_ids, device)

    print("=== H2.4b COMMON TARGET IG ===")
    print("Device:", device)
    print("Patients:", len(val_ids))
    print("IG target: true diagnostic class")
    print("Order:", "->".join(MODS))
    print("No training. Validation only.", flush=True)

    records = []

    for name in MODELS:
        for seed in SEEDS:
            model = load_trained_model(
                name, seed, cfg, h1, h2, device
            )

            for j, row_id in enumerate(val_ids):
                rid = int(index.iloc[row_id]["RID"])

                sample = {
                    m: x[m][j:j+1]
                    for m in MODS
                }

                target = int(y[j])

                with torch.no_grad():
                    predicted = int(
                        model(sample, MODS)
                        .argmax(dim=1)
                        .item()
                    )

                signed, absolute, ablation, error, delta = (
                    h1.explain(
                        model=model,
                        sample=sample,
                        order=MODS,
                        target=target,
                        device=device,
                        steps=STEPS,
                    )
                )

                values = np.array(
                    [signed[m] for m in MODS],
                    dtype=float
                )

                denominator = float(
                    np.abs(values).sum()
                )

                assert np.isfinite(values).all()
                assert np.isfinite(denominator)
                assert np.isfinite(error)
                assert np.isfinite(delta)

                valid = denominator > EPS

                profile = (
                    values / denominator
                    if valid
                    else np.full(3, np.nan)
                )

                records.append({
                    "model": name,
                    "seed": seed,
                    "RID": rid,
                    "true_class": target,
                    "predicted_class": predicted,
                    "prediction_correct": predicted == target,
                    "ig_signed_mri": values[0],
                    "ig_signed_pet": values[1],
                    "ig_signed_clinical": values[2],
                    "profile_mri": profile[0],
                    "profile_pet": profile[1],
                    "profile_clinical": profile[2],
                    "signed_denominator": denominator,
                    "near_zero_profile": not valid,
                    "completeness_error": float(error),
                    "logit_difference": float(delta),
                })

            print(
                f"{name:24s} seed={seed}: "
                "82 patients completed",
                flush=True
            )

            del model

    attributions = pd.DataFrame(records)

    assert len(attributions) == 6 * 4 * 82
    assert not attributions.duplicated(
        ["model", "seed", "RID"]
    ).any()

    assert attributions.groupby(
        ["model", "seed"]
    ).size().eq(82).all()

    # Six seed pairs, for every patient and model.
    pairs = []

    for (name, rid), group in attributions.groupby(
        ["model", "RID"]
    ):
        assert set(group["seed"]) == set(SEEDS)

        by_seed = {
            int(row.seed): row
            for row in group.itertuples(index=False)
        }

        for seed_a, seed_b in itertools.combinations(
            SEEDS, 2
        ):
            a = by_seed[seed_a]
            b = by_seed[seed_b]

            assert a.true_class == b.true_class

            valid = (
                not a.near_zero_profile
                and not b.near_zero_profile
            )

            if valid:
                pa = np.array([
                    a.profile_mri,
                    a.profile_pet,
                    a.profile_clinical,
                ])

                pb = np.array([
                    b.profile_mri,
                    b.profile_pet,
                    b.profile_clinical,
                ])

                distance = float(
                    np.abs(pa - pb).sum()
                )
            else:
                distance = np.nan

            pairs.append({
                "model": name,
                "RID": int(rid),
                "seed_a": seed_a,
                "seed_b": seed_b,
                "target_class": int(a.true_class),
                "same_predicted_class": (
                    a.predicted_class == b.predicted_class
                ),
                "both_correct": (
                    a.prediction_correct
                    and b.prediction_correct
                ),
                "valid_profile_pair": bool(valid),
                "signed_IG_L1_between_seeds": distance,
            })

    paired = pd.DataFrame(pairs)

    assert len(paired) == 6 * 82 * 6
    assert not paired.duplicated(
        ["model", "RID", "seed_a", "seed_b"]
    ).any()

    summary = paired.groupby("model").agg(
        total_pairs=("RID", "size"),
        valid_pairs=("valid_profile_pair", "sum"),
        same_prediction_rate=(
            "same_predicted_class", "mean"
        ),
        mean_L1=("signed_IG_L1_between_seeds", "mean"),
        median_L1=("signed_IG_L1_between_seeds", "median"),
        std_L1=("signed_IG_L1_between_seeds", "std"),
    )

    quality = attributions.groupby("model").agg(
        minimum_denominator=("signed_denominator", "min"),
        near_zero_count=("near_zero_profile", "sum"),
        median_completeness_error=(
            "completeness_error", "median"
        ),
        max_completeness_error=(
            "completeness_error", "max"
        ),
    )

    assert paired.groupby("model").size().eq(492).all()

    # We retain invalid cases rather than silently excluding them.
    # The summary explicitly reports how many pairs remain valid.

    OUT.mkdir(parents=True, exist_ok=False)

    attributions.to_csv(
        OUT / "common_target_attributions.csv",
        index=False,
    )
    paired.to_csv(
        OUT / "common_target_seed_pairs.csv",
        index=False,
    )
    summary.to_csv(
        OUT / "common_target_summary.csv",
    )
    quality.to_csv(
        OUT / "quality_audit.csv",
    )

    script_sha = hashlib.sha256(
        Path(__file__).read_bytes()
    ).hexdigest()

    (OUT / "protocol.json").write_text(
        json.dumps({
            "experiment": "H2.4b",
            "scope": "validation_only_exploratory",
            "patients": 82,
            "seeds": list(SEEDS),
            "models": list(MODELS),
            "comparison": "cross_seed_fixed_target",
            "target_definition": "true_diagnostic_class",
            "order": list(MODS),
            "baseline": "zero_embedding",
            "ig_steps": STEPS,
            "integration": "midpoint",
            "denominator_threshold": EPS,
            "invalid_pair_policy": "retain_and_mark_nan",
            "training_performed": False,
            "test_used": False,
            "script_sha256": script_sha,
        }, indent=2),
        encoding="utf-8",
    )

    print("\n=== H2.4b COMMON TARGET SUMMARY ===")
    print(summary.round(6).to_string())

    print("\n=== H2.4b QUALITY AUDIT ===")
    print(quality.round(6).to_string())

    print("\nH2.4b PASSED — VALIDATION ONLY")
    print("Output:", OUT)


if __name__ == "__main__":
    main()
