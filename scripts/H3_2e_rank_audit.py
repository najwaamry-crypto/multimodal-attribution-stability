from pathlib import Path
from itertools import permutations, combinations
import importlib.util
import json
import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/h3_2e_rank_audit_v1"
OLD = ROOT / "results/h3_2b_progressive_deletion_v1"

SEEDS = (7, 19, 123, 2026)
MODS = ("mri", "pet", "clinical")
REF = "->".join(MODS)
ORDERS = list(permutations(MODS))
MODELS = (
    "E01_fixed", "E02_random",
    "E08_invariant", "E09_invariant_matched",
    "T01_positional", "T02_no_position"
)

SUBSETS = [
    frozenset(c)
    for n in range(4)
    for c in combinations(MODS, n)
]
assert len(SUBSETS) == 8

def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module

def load_model(name, seed, cfg, h1, h2, device):
    if not name.startswith("T"):
        return h1.load_model(name, seed, cfg, device)

    model = h2.TransformerFusion(
        positional=name == "T01_positional"
    ).to(device)

    ckpt = torch.load(
        ROOT / "results/h2_transformer_validation_v1"
        / f"{name}_seed{seed}.pt",
        map_location="cpu",
        weights_only=True
    )
    assert int(ckpt["seed"]) == seed
    model.load_state_dict(
        ckpt["model_state_dict"], strict=True
    )
    return model.eval()

def rank_score(values, chosen):
    # Midrank normalized to [0,1].
    # Expected random-order score = 0.5.
    values = np.asarray(values, dtype=float)
    assert values.shape == (6,)
    v = values[chosen]

    atol = 1e-7
    lower = np.sum(values < v - atol)
    equal = np.sum(np.abs(values - v) <= atol)

    assert equal >= 1

    return float(
        (lower + 0.5 * (equal - 1)) / 5.0
    )

def main():
    h1 = load_module(
        "h1_h32e",
        ROOT / "scripts/E20c_h1_final_evaluator.py"
    )
    h2 = load_module(
        "h2_h32e",
        ROOT / "scripts/H2_2f_train_transformers.py"
    )

    cfg = json.loads(
        (ROOT / "configs/pilot_h1_v1.json").read_text()
    )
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
        "experiment": "H3.2e",
        "scope": "exploratory_validation_only",
        "models": list(MODELS),
        "seeds": list(SEEDS),
        "patients": 82,
        "target": "reference_order_predicted_logit",
        "ranking": "absolute_signed_IG_modality_sum",
        "baseline": "zero_embedding",
        "deletion_orders": 6,
        "comparison_steps": [1, 2],
        "rank_metric": "normalized_midrank",
        "higher_is_better": True,
        "random_expected_score": 0.5,
        "training": False,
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

    print("=== H3.2e EXACT DELETION RANK ===")
    print("Device:", device)
    print("Patients: 82 | Models: 6 | Seeds: 4")
    print("Random-order expected score: 0.5")

    for seed in SEEDS:
        for name in MODELS:
            dest = OUT / f"{name}_seed{seed}.csv"

            if dest.exists():
                previous = pd.read_csv(dest)
                assert len(previous) == 82
                assert set(previous["seed"]) == {seed}
                assert set(previous["model"]) == {name}
                assert previous["RID"].nunique() == 82
                print(
                    f"SKIP {name} seed={seed}",
                    flush=True
                )
                continue

            old = pd.read_csv(
                OLD / f"{name}_seed{seed}.csv"
            )
            assert len(old) == 82
            assert not old["RID"].duplicated().any()
            lookup = old.set_index("RID")

            model = load_model(
                name, seed, cfg, h1, h2, device
            )
            rows = []

            for j, row_id in enumerate(val_ids):
                rid = int(index.iloc[row_id]["RID"])
                record = lookup.loc[rid]
                target = int(record["target_class"])

                sample = {
                    m: x[m][j:j+1]
                    for m in MODS
                }

                logits = {}
                with torch.no_grad():
                    for removed in SUBSETS:
                        inputs = {
                            m: (
                                torch.zeros_like(sample[m])
                                if m in removed
                                else sample[m]
                            )
                            for m in MODS
                        }
                        logits[removed] = float(
                            model(inputs, MODS)[0, target].item()
                        )

                full = logits[frozenset()]
                drops_signed = []
                drops_absolute = []

                for order in ORDERS:
                    drops = [
                        full - logits[frozenset(order[:k])]
                        for k in (1, 2)
                    ]
                    drops_signed.append(float(np.mean(drops)))
                    drops_absolute.append(
                        float(np.mean(np.abs(drops)))
                    )

                signed = np.array(drops_signed)
                absolute = np.array(drops_absolute)

                ig_order = tuple(
                    record["ig_deletion_order"].split("->")
                )
                assert ig_order in ORDERS
                chosen = ORDERS.index(ig_order)

                assert np.isclose(
                    signed[chosen],
                    record["ig_signed_drop"],
                    atol=1e-5, rtol=0
                )
                assert np.isclose(
                    absolute[chosen],
                    record["ig_absolute_change"],
                    atol=1e-5, rtol=0
                )
                assert np.isclose(
                    signed.mean(),
                    record["random_signed_drop"],
                    atol=1e-5, rtol=0
                )
                assert np.isclose(
                    absolute.mean(),
                    record["random_absolute_change"],
                    atol=1e-5, rtol=0
                )

                rows.append({
                    "model": name,
                    "seed": seed,
                    "RID": rid,
                    "rank_signed": rank_score(
                        signed, chosen
                    ),
                    "rank_absolute": rank_score(
                        absolute, chosen
                    ),
                    "ig_signed_advantage": float(
                        signed[chosen] - signed.mean()
                    ),
                    "ig_absolute_advantage": float(
                        absolute[chosen] - absolute.mean()
                    ),
                })

            frame = pd.DataFrame(rows)
            assert len(frame) == 82
            assert frame["RID"].is_unique

            temp = dest.with_suffix(".csv.tmp")
            frame.to_csv(temp, index=False)
            temp.replace(dest)

            print(
                f"COMPLETED {name:24s} seed={seed} "
                f"signed_rank={frame['rank_signed'].mean():.4f} "
                f"absolute_rank={frame['rank_absolute'].mean():.4f}",
                flush=True
            )

            del model

    data = pd.concat(
        [
            pd.read_csv(
                OUT / f"{name}_seed{seed}.csv"
            )
            for seed in SEEDS
            for name in MODELS
        ],
        ignore_index=True
    )

    assert len(data) == 1968
    assert not data.duplicated(
        ["model", "seed", "RID"]
    ).any()

    per_seed = (
        data.groupby(["model", "seed"])
        .agg(
            rank_signed=("rank_signed", "mean"),
            rank_absolute=("rank_absolute", "mean"),
        )
        .reset_index()
    )

    summary = (
        per_seed.groupby("model")
        .agg(
            signed_mean=("rank_signed", "mean"),
            signed_seed_sd=("rank_signed", "std"),
            absolute_mean=("rank_absolute", "mean"),
            absolute_seed_sd=("rank_absolute", "std"),
        )
    )

    per_seed.to_csv(
        OUT / "per_seed_summary.csv", index=False
    )
    summary.to_csv(
        OUT / "four_seed_summary.csv"
    )

    print("\n=== H3.2e SCALE-FREE RANK SUMMARY ===")
    print(summary.round(6).to_string())

    print("\nH3.2e PASSED — VALIDATION ONLY")
    print("No training, no test access")
    print("Output:", OUT)

if __name__ == "__main__":
    main()
