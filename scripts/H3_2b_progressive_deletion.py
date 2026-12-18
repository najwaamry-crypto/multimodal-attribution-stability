from pathlib import Path
from itertools import permutations, combinations
import importlib.util
import json
import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/h3_2b_progressive_deletion_v1"
CFG = ROOT / "configs/pilot_h1_v1.json"

SEEDS = (7, 19, 123, 2026)
MODS = ("mri", "pet", "clinical")
REF = "->".join(MODS)
ORDERS = list(permutations(MODS))
MODELS = (
    "E01_fixed", "E02_random",
    "E08_invariant", "E09_invariant_matched",
    "T01_positional", "T02_no_position"
)

def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module

def trained_model(name, seed, cfg, h1, h2, device):
    if not name.startswith("T"):
        return h1.load_model(name, seed, cfg, device)

    model = h2.TransformerFusion(
        positional=(name == "T01_positional")
    ).to(device)

    path = (
        ROOT / "results/h2_transformer_validation_v1"
        / f"{name}_seed{seed}.pt"
    )
    ckpt = torch.load(
        path, map_location="cpu", weights_only=True
    )
    assert int(ckpt["seed"]) == seed
    model.load_state_dict(
        ckpt["model_state_dict"], strict=True
    )
    return model.eval()

def all_subsets():
    return [
        frozenset(c)
        for k in range(4)
        for c in combinations(MODS, k)
    ]

SUBSETS = all_subsets()
assert len(SUBSETS) == 8

def deletion_scores(logits, removal_order):
    drops = []
    for k in range(4):
        removed = frozenset(removal_order[:k])
        drops.append(logits[frozenset()] - logits[removed])

    assert abs(drops[0]) < 1e-7

    # Endpoints are identical across the six orders,
    # so compare only the two intermediate steps.
    signed = float(np.mean(drops[1:3]))
    magnitude = float(np.mean(np.abs(drops[1:3])))
    return signed, magnitude

def main():
    h1 = load_module(
        "h1_h32b",
        ROOT / "scripts/E20c_h1_final_evaluator.py"
    )
    h2 = load_module(
        "h2_h32b",
        ROOT / "scripts/H2_2f_train_transformers.py"
    )

    cfg = json.loads(CFG.read_text())
    index = h1.get_index(cfg)

    val_ids = np.where(
        index["split"].to_numpy() == "val"
    )[0]
    assert len(val_ids) == 82

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )
    x = h1.tensor_features(cfg, val_ids, device)

    protocol = {
        "experiment": "H3.2b",
        "scope": "exploratory_validation_only",
        "seeds": list(SEEDS),
        "models": list(MODELS),
        "patients": 82,
        "presentation_order": list(MODS),
        "ig_source": "H2.3 reference-order zero-baseline IG",
        "ig_ranking": "descending absolute signed modality IG",
        "deletion_baseline": "zero_embedding",
        "target": "reference_order_predicted_logit",
        "control": "exact_mean_over_six_deletion_orders",
        "scores": [
            "signed_logit_drop",
            "absolute_logit_change"
        ],
        "comparison_steps": [1, 2],
        "training_performed": False,
        "test_used": False
    }

    OUT.mkdir(parents=True, exist_ok=True)
    protocol_path = OUT / "protocol.json"

    if protocol_path.exists():
        assert json.loads(protocol_path.read_text()) == protocol
    else:
        assert not list(OUT.glob("*.csv"))
        protocol_path.write_text(
            json.dumps(protocol, indent=2)
        )

    print("=== H3.2b PROGRESSIVE DELETION ===")
    print("Device:", device)
    print("Patients: 82 | Models: 6 | Seeds: 4")
    print("Eight unique ablation states per patient")

    for seed in SEEDS:
        source = (
            ROOT / "results"
            / f"h2_xai_validation_seed{seed}_v1"
            / "xai_per_order.csv"
        )

        ig_data = pd.read_csv(source)
        ig_data = ig_data[
            (ig_data["seed"] == seed) &
            (ig_data["order"] == REF)
        ].copy()

        assert len(ig_data) == 6 * 82
        assert not ig_data.duplicated(
            ["model", "RID"]
        ).any()

        lookup = ig_data.set_index(["model", "RID"])

        for name in MODELS:
            path = OUT / f"{name}_seed{seed}.csv"

            if path.exists():
                previous = pd.read_csv(path)
                assert len(previous) == 82
                assert set(previous["model"]) == {name}
                assert set(previous["seed"]) == {seed}
                assert previous["RID"].nunique() == 82
                assert previous["RID"].notna().all()
                print(f"SKIP {name} seed={seed}", flush=True)
                continue

            model = trained_model(
                name, seed, cfg, h1, h2, device
            )
            rows = []

            for j, row_id in enumerate(val_ids):
                rid = int(index.iloc[row_id]["RID"])
                sample = {
                    m: x[m][j:j+1]
                    for m in MODS
                }

                record = lookup.loc[(name, rid)]
                target = int(record["target_class"])

                ig = {
                    m: float(record[f"ig_signed_{m}"])
                    for m in MODS
                }
                assert all(np.isfinite(v) for v in ig.values())

                ig_order = tuple(
                    sorted(MODS, key=lambda m: -abs(ig[m]))
                )

                logits = {}

                with torch.no_grad():
                    for removed in SUBSETS:
                        modified = {
                            m: (
                                torch.zeros_like(sample[m])
                                if m in removed
                                else sample[m]
                            )
                            for m in MODS
                        }
                        logits[removed] = float(
                            model(modified, MODS)[0, target].item()
                        )

                # Independent check against previously
                # saved single-modality ablations.
                for m in MODS:
                    observed = (
                        logits[frozenset()]
                        - logits[frozenset([m])]
                    )
                    expected = float(
                        record[f"ablation_delta_{m}"]
                    )
                    assert np.isclose(
                        observed, expected,
                        rtol=0, atol=1e-5
                    ), (
                        f"Ablation mismatch: {name}, "
                        f"seed={seed}, {m}"
                    )

                scores = [
                    deletion_scores(logits, order)
                    for order in ORDERS
                ]
                signed_scores = np.array(
                    [s[0] for s in scores]
                )
                magnitude_scores = np.array(
                    [s[1] for s in scores]
                )

                ig_idx = ORDERS.index(ig_order)

                ig_signed = float(signed_scores[ig_idx])
                random_signed = float(signed_scores.mean())
                ig_magnitude = float(magnitude_scores[ig_idx])
                random_magnitude = float(magnitude_scores.mean())

                rows.append({
                    "model": name,
                    "seed": seed,
                    "RID": rid,
                    "target_class": target,
                    "ig_deletion_order": "->".join(ig_order),
                    "ig_signed_drop": ig_signed,
                    "random_signed_drop": random_signed,
                    "ig_minus_random_signed": (
                        ig_signed - random_signed
                    ),
                    "ig_absolute_change": ig_magnitude,
                    "random_absolute_change": random_magnitude,
                    "ig_minus_random_absolute": (
                        ig_magnitude - random_magnitude
                    ),
                    "signed_oracle_max": float(
                        signed_scores.max()
                    ),
                    "signed_oracle_min": float(
                        signed_scores.min()
                    ),
                    "signed_better_than_random": bool(
                        ig_signed > random_signed
                    ),
                    "absolute_better_than_random": bool(
                        ig_magnitude > random_magnitude
                    ),
                    "full_target_logit": logits[frozenset()],
                    "zero_target_logit": logits[frozenset(MODS)],
                })

            frame = pd.DataFrame(rows)
            assert len(frame) == 82
            assert frame["RID"].is_unique

            temp = path.with_suffix(".csv.tmp")
            frame.to_csv(temp, index=False)
            temp.replace(path)

            print(
                f"COMPLETED {name:24s} seed={seed} "
                f"signed_advantage="
                f"{frame['ig_minus_random_signed'].mean():+.6f} "
                f"absolute_advantage="
                f"{frame['ig_minus_random_absolute'].mean():+.6f}",
                flush=True
            )

            del model

    combined = pd.concat(
        [
            pd.read_csv(
                OUT / f"{name}_seed{seed}.csv"
            )
            for name in MODELS
            for seed in SEEDS
        ],
        ignore_index=True
    )

    assert len(combined) == 6 * 4 * 82
    assert not combined.duplicated(
        ["model", "seed", "RID"]
    ).any()

    per_seed = (
        combined.groupby(["model", "seed"])
        .agg(
            n=("RID", "size"),
            signed_advantage=("ig_minus_random_signed", "mean"),
            absolute_advantage=("ig_minus_random_absolute", "mean"),
            signed_win_rate=("signed_better_than_random", "mean"),
            absolute_win_rate=("absolute_better_than_random", "mean")
        )
        .reset_index()
    )

    summary = (
        per_seed.groupby("model")
        .agg(
            signed_mean=("signed_advantage", "mean"),
            signed_seed_sd=("signed_advantage", "std"),
            absolute_mean=("absolute_advantage", "mean"),
            absolute_seed_sd=("absolute_advantage", "std"),
            signed_win_rate=("signed_win_rate", "mean"),
            absolute_win_rate=("absolute_win_rate", "mean")
        )
    )

    per_seed.to_csv(
        OUT / "per_seed_summary.csv", index=False
    )
    summary.to_csv(
        OUT / "four_seed_summary.csv"
    )

    print("\n=== H3.2b FOUR-SEED SUMMARY ===")
    print(summary.round(6).to_string())

    print("\nH3.2b PASSED — VALIDATION ONLY")
    print("No training. No test evaluation.")
    print("Output:", OUT)

if __name__ == "__main__":
    main()
