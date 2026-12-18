from pathlib import Path
from itertools import permutations
import importlib.util
import json
import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/a5_4_gi_validation_v1"

MODS = ("mri", "pet", "clinical")
ORDERS = list(permutations(MODS))
REF = MODS
REF_STR = "->".join(REF)

SEEDS = (7, 19, 123, 2026)
MODELS = (
    "E01_fixed",
    "E02_random",
    "E08_invariant",
    "E09_invariant_matched",
    "T01_positional",
    "T02_no_position",
)

def import_file(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module

def load_model(name, seed, cfg, h1, h2, device):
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

def normalized(values):
    values = np.asarray(values, dtype=np.float64)
    assert values.shape == (3,)
    assert np.isfinite(values).all()

    denom = np.abs(values).sum()
    assert denom > 1e-8, "Near-zero attribution denominator"

    return values / denom

def gi_profile(model, sample, order, target):
    inputs = {
        m: sample[m].detach()
        .clone().requires_grad_(True)
        for m in MODS
    }

    logits = model(inputs, order)

    grads = torch.autograd.grad(
        logits[0, target],
        [inputs[m] for m in MODS],
    )

    values = np.array([
        float(
            (inputs[m].detach() * grad).sum().item()
        )
        for m, grad in zip(MODS, grads)
    ])

    return normalized(values)

def main():
    assert torch.cuda.is_available(), "CUDA required"

    device = torch.device("cuda")

    h1 = import_file(
        "h1_a54",
        ROOT / "scripts/E20c_h1_final_evaluator.py"
    )
    h2 = import_file(
        "h2_a54",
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
    assert index.iloc[val_ids]["RID"].is_unique

    features = h1.tensor_features(
        cfg, val_ids, device
    )

    protocol = {
        "experiment": "A5.4",
        "scope": "exploratory_validation_only",
        "method": "Gradient x Input",
        "attribution": "signed sum per modality",
        "normalization": "sum absolute signed modality sums",
        "reference_order": REF_STR,
        "comparison": "reference vs five other orders",
        "target": "H2 reference-order predicted class",
        "models": list(MODELS),
        "seeds": list(SEEDS),
        "patients": 82,
        "new_training": False,
        "test_access": False,
    }

    OUT.mkdir(parents=True, exist_ok=True)
    protocol_path = OUT / "protocol.json"

    if protocol_path.exists():
        assert json.loads(
            protocol_path.read_text()
        ) == protocol
    else:
        assert not list(OUT.glob("*.csv"))
        protocol_path.write_text(
            json.dumps(protocol, indent=2)
        )

    print("=== A5.4 GI FULL VALIDATION ===")
    print("Device:", device)
    print("Models: 6 | Seeds: 4 | Patients: 82 | Orders: 6")

    for seed in SEEDS:
        source = (
            ROOT / "results"
            / f"h2_xai_validation_seed{seed}_v1"
            / "xai_per_order.csv"
        )

        reference = pd.read_csv(source)

        assert len(reference) == 6 * 82 * 6
        assert set(reference["seed"]) == {seed}

        for name in MODELS:
            dest = OUT / f"{name}_seed{seed}.csv"

            if dest.exists():
                existing = pd.read_csv(dest)
                assert len(existing) == 82
                assert existing["RID"].nunique() == 82
                assert set(existing["model"]) == {name}
                assert set(existing["seed"]) == {seed}
                print(
                    f"SKIP {name} seed={seed}",
                    flush=True
                )
                continue

            subset = reference[
                reference["model"] == name
            ].copy()

            assert len(subset) == 82 * 6
            assert not subset.duplicated(
                ["RID", "order"]
            ).any()

            lookup = subset.set_index(
                ["RID", "order"]
            )

            model = load_model(
                name, seed, cfg, h1, h2, device
            )
            rows = []

            for j, row_id in enumerate(val_ids):
                rid = int(index.iloc[row_id]["RID"])

                sample = {
                    m: features[m][j:j+1]
                    for m in MODS
                }

                ref_record = lookup.loc[
                    (rid, REF_STR)
                ]
                target = int(
                    ref_record["target_class"]
                )

                gi = {}
                ig = {}

                for order in ORDERS:
                    order_str = "->".join(order)
                    saved = lookup.loc[
                        (rid, order_str)
                    ]

                    assert int(
                        saved["target_class"]
                    ) == target

                    gi[order] = gi_profile(
                        model, sample, order, target
                    )

                    ig[order] = normalized([
                        float(
                            saved[f"ig_signed_{m}"]
                        )
                        for m in MODS
                    ])

                gi_distances = [
                    float(np.abs(
                        gi[order] - gi[REF]
                    ).sum())
                    for order in ORDERS
                    if order != REF
                ]

                ig_distances = [
                    float(np.abs(
                        ig[order] - ig[REF]
                    ).sum())
                    for order in ORDERS
                    if order != REF
                ]

                rows.append({
                    "model": name,
                    "seed": seed,
                    "RID": rid,
                    "target_class": target,
                    "gi_mean_L1": float(
                        np.mean(gi_distances)
                    ),
                    "gi_max_L1": float(
                        np.max(gi_distances)
                    ),
                    "ig_mean_L1": float(
                        np.mean(ig_distances)
                    ),
                    "ig_max_L1": float(
                        np.max(ig_distances)
                    ),
                })

                if (j + 1) % 20 == 0:
                    print(
                        f"{name} seed={seed}: "
                        f"{j+1}/82",
                        flush=True
                    )

            frame = pd.DataFrame(rows)

            assert len(frame) == 82
            assert frame["RID"].is_unique

            if name in (
                "E08_invariant",
                "E09_invariant_matched",
                "T02_no_position",
            ):
                assert frame["gi_max_L1"].max() < 1e-4

            temp = dest.with_suffix(".csv.tmp")
            frame.to_csv(temp, index=False)
            temp.replace(dest)

            print(
                f"COMPLETED {name:24s} "
                f"seed={seed} "
                f"GI={frame['gi_mean_L1'].mean():.6f} "
                f"IG={frame['ig_mean_L1'].mean():.6f}",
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

    assert len(data) == 6 * 4 * 82
    assert not data.duplicated(
        ["model", "seed", "RID"]
    ).any()

    per_seed = (
        data.groupby(["model", "seed"])
        .agg(
            gi_L1=("gi_mean_L1", "mean"),
            ig_L1=("ig_mean_L1", "mean"),
        )
        .reset_index()
    )

    summary = (
        per_seed.groupby("model")
        .agg(
            gi_mean=("gi_L1", "mean"),
            gi_seed_sd=("gi_L1", "std"),
            ig_mean=("ig_L1", "mean"),
            ig_seed_sd=("ig_L1", "std"),
        )
    )

    per_seed.to_csv(
        OUT / "per_seed_summary.csv",
        index=False
    )
    summary.to_csv(
        OUT / "four_seed_summary.csv"
    )

    print("\n=== A5.4 GI VS IG FOUR-SEED SUMMARY ===")
    print(summary.round(6).to_string())

    print("\n=== A5.4 E02 MINUS E01 ===")

    for method in ("gi_L1", "ig_L1"):
        wide = per_seed.pivot(
            index="seed",
            columns="model",
            values=method
        )

        diff = (
            wide["E02_random"]
            - wide["E01_fixed"]
        )

        print(method)
        print(diff.round(6).to_string())
        print("Mean difference:", round(diff.mean(), 6))

    print("\nA5.4 PASSED — VALIDATION ONLY")
    print("No training, no test evaluation")
    print("Output:", OUT)

if __name__ == "__main__":
    main()
