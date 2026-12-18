import importlib.util
import itertools
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/h2_5h_multireference_seed2026_v1"

SEED = 2026
STEPS = 64
EPS = 1e-8
MODS = ("mri", "pet", "clinical")
ORDERS = list(itertools.permutations(MODS))
REF = "->".join(MODS)

MODELS = (
    "E01_fixed",
    "E02_random",
    "E08_invariant",
    "E09_invariant_matched",
    "T01_positional",
    "T02_no_position",
)

ZERO_SOURCE = (
    ROOT / "results/h2_xai_validation_seed2026_v1"
    / "xai_per_order.csv"
)

def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module

def normalize(v):
    d = np.abs(v).sum()
    return v / d if d > EPS else np.full(3, np.nan)

def distance(a, b):
    if not np.isfinite(a).all() or not np.isfinite(b).all():
        return np.nan
    return float(np.abs(a - b).sum())

def load_model(name, h1, h2, cfg, device):
    if not name.startswith("T"):
        return h1.load_model(name, SEED, cfg, device)

    model = h2.TransformerFusion(
        positional=name == "T01_positional"
    ).to(device)

    path = (
        ROOT / "results/h2_transformer_validation_v1"
        / f"{name}_seed{SEED}.pt"
    )

    ckpt = torch.load(
        path, map_location="cpu", weights_only=True
    )
    assert int(ckpt["seed"]) == SEED

    model.load_state_dict(
        ckpt["model_state_dict"], strict=True
    )
    return model.eval()

def ig(model, sample, baseline, order, target, device):
    alpha = (
        (torch.arange(STEPS, device=device) + 0.5) / STEPS
    ).view(STEPS, 1)

    delta = {
        m: sample[m] - baseline[m]
        for m in MODS
    }

    z = {
        m: (
            baseline[m] + alpha * delta[m]
        ).detach().requires_grad_(True)
        for m in MODS
    }

    logits = model(z, order)
    grads = torch.autograd.grad(
        logits[:, target].sum(),
        tuple(z[m] for m in MODS)
    )

    signed = np.array([
        float(
            (delta[m][0] * grads[k].mean(dim=0))
            .sum().detach().item()
        )
        for k, m in enumerate(MODS)
    ])

    with torch.no_grad():
        actual_delta = float((
            model(sample, order)[0, target]
            - model(baseline, order)[0, target]
        ).item())

    error = abs(signed.sum() - actual_delta)

    return signed, error, actual_delta

def main():
    h1 = load_module(
        "h1_h25f",
        ROOT / "scripts/E20c_h1_final_evaluator.py"
    )
    h2 = load_module(
        "h2_h25f",
        ROOT / "scripts/H2_2f_train_transformers.py"
    )

    cfg = json.loads(
        (ROOT / "configs/pilot_h1_v1.json").read_text()
    )

    index = h1.get_index(cfg)
    train_ids = np.where(
        index["split"].to_numpy() == "train"
    )[0]
    val_ids = np.where(
        index["split"].to_numpy() == "val"
    )[0]

    assert len(train_ids) == 576
    assert len(val_ids) == 82

    rng = np.random.default_rng(20261122)
    reference_ids = rng.choice(
        train_ids, size=4, replace=False
    )

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    x_val = h1.tensor_features(cfg, val_ids, device)
    x_ref = h1.tensor_features(cfg, reference_ids, device)

    zero = pd.read_csv(ZERO_SOURCE)
    zero = zero[zero["seed"] == SEED].copy()

    assert len(zero) == 6 * 82 * 6
    assert set(zero["model"]) == set(MODELS)
    assert not zero.duplicated(
        ["model", "seed", "RID", "order"]
    ).any()

    zero = zero.set_index(
        ["model", "RID", "order"]
    )

    manifest = {
        "experiment": "H2.5f",
        "scope": "validation_only",
        "seed": SEED,
        "steps": STEPS,
        "modalities": list(MODS),
        "reference_rids": [
            int(x) for x in
            index.iloc[reference_ids]["RID"]
        ],
        "reference_row_indices": [
            int(x) for x in reference_ids
        ],
        "target": "reference_order_predicted_class",
        "baseline": "mean_of_four_train_reference_IG",
        "normalization": "signed_attributions_after_averaging",
        "zero_comparison": str(ZERO_SOURCE.relative_to(ROOT)),
        "test_used": False,
    }

    OUT.mkdir(parents=True, exist_ok=True)
    manifest_path = OUT / "protocol.json"

    if manifest_path.exists():
        assert json.loads(
            manifest_path.read_text()
        ) == manifest, "Protocol mismatch: refusing resume"
    else:
        assert not list(OUT.glob("*.csv")), (
            "Unexpected files without protocol"
        )
        manifest_path.write_text(
            json.dumps(manifest, indent=2)
        )

    print("=== H2.5f MULTI-REFERENCE VALIDATION ===")
    print("Device:", device)
    print("Seed:", SEED)
    print("Patients:", len(val_ids))
    print("Orders:", len(ORDERS))
    print("Output:", OUT, flush=True)

    for name in MODELS:
        path = OUT / f"{name}_per_order.csv"

        if path.exists():
            existing = pd.read_csv(path)
            assert len(existing) == 82 * 6
            assert set(existing["model"]) == {name}
            assert set(existing["seed"]) == {SEED}
            assert existing["RID"].nunique() == 82
            assert not existing.duplicated(
                ["RID", "order"]
            ).any()
            print(f"SKIP completed: {name}", flush=True)
            continue

        model = load_model(
            name, h1, h2, cfg, device
        )

        rows = []

        for j, row_id in enumerate(val_ids):
            rid = int(index.iloc[row_id]["RID"])
            sample = {
                m: x_val[m][j:j+1]
                for m in MODS
            }

            with torch.no_grad():
                target = int(
                    model(sample, MODS).argmax(1).item()
                )

            patient = []

            for order in ORDERS:
                order_text = "->".join(order)
                old = zero.loc[(name, rid, order_text)]

                assert int(old["target_class"]) == target

                old_signed = np.array([
                    float(old[f"ig_signed_{m}"])
                    for m in MODS
                ])

                # Same four complete training patients
                # supply all three modality baselines.
                signed_refs = []
                errors = []
                deltas = []

                for k in range(4):
                    baseline = {
                        m: x_ref[m][k:k+1]
                        for m in MODS
                    }

                    signed, err, delta = ig(
                        model, sample, baseline,
                        order, target, device
                    )

                    signed_refs.append(signed)
                    errors.append(err)
                    deltas.append(delta)

                average_signed = np.mean(
                    signed_refs, axis=0
                )

                # Completeness of the averaged attribution.
                avg_delta = float(np.mean(deltas))
                avg_completeness = abs(
                    float(average_signed.sum()) - avg_delta
                )

                patient.append({
                    "model": name,
                    "seed": SEED,
                    "RID": rid,
                    "order": order_text,
                    "target_class": target,
                    "zero_signed_mri": old_signed[0],
                    "zero_signed_pet": old_signed[1],
                    "zero_signed_clinical": old_signed[2],
                    "multi_signed_mri": average_signed[0],
                    "multi_signed_pet": average_signed[1],
                    "multi_signed_clinical": average_signed[2],
                    "multi_denominator": float(
                        np.abs(average_signed).sum()
                    ),
                    "multi_completeness_error": avg_completeness,
                    "max_reference_ig_error": max(errors),
                    "_zero_profile": normalize(old_signed),
                    "_multi_profile": normalize(average_signed),
                })

            ref_zero = patient[0]["_zero_profile"]
            ref_multi = patient[0]["_multi_profile"]

            for record in patient:
                z = record.pop("_zero_profile")
                m = record.pop("_multi_profile")

                record["zero_L1"] = distance(z, ref_zero)
                record["multi_L1"] = distance(m, ref_multi)

                rows.append(record)

            if (j + 1) % 20 == 0:
                print(
                    f"{name}: {j+1}/82 patients",
                    flush=True
                )

        frame = pd.DataFrame(rows)

        assert len(frame) == 492
        assert not frame.duplicated(
            ["RID", "order"]
        ).any()

        valid = frame["multi_L1"].notna()
        assert valid.all(), (
            f"Near-zero multi-reference profile: {name}"
        )

        if name in (
            "E08_invariant",
            "E09_invariant_matched",
            "T02_no_position"
        ):
            assert frame["multi_L1"].max() < 1e-4

        temp = OUT / f"{name}_per_order.csv.tmp"
        frame.to_csv(temp, index=False)
        temp.replace(path)

        alt = frame[frame["order"] != REF]
        print(
            f"COMPLETED {name:24s} "
            f"zero={alt['zero_L1'].mean():.6f} "
            f"multi={alt['multi_L1'].mean():.6f} "
            f"max_completeness="
            f"{frame['multi_completeness_error'].max():.6f}",
            flush=True
        )

        del model

    combined = pd.concat(
        [
            pd.read_csv(
                OUT / f"{name}_per_order.csv"
            )
            for name in MODELS
        ],
        ignore_index=True
    )

    assert len(combined) == 6 * 82 * 6

    summary = (
        combined[combined["order"] != REF]
        .groupby("model")
        .agg(
            mean_zero_L1=("zero_L1", "mean"),
            mean_multi_L1=("multi_L1", "mean"),
            sd_zero_L1=("zero_L1", "std"),
            sd_multi_L1=("multi_L1", "std"),
            valid_comparisons=("multi_L1", "count"),
        )
    )

    summary["multi_minus_zero"] = (
        summary["mean_multi_L1"]
        - summary["mean_zero_L1"]
    )

    summary.to_csv(
        OUT / "h2_5f_summary.csv"
    )

    print("\n=== H2.5f SUMMARY ===")
    print(summary.round(6).to_string())

    print("\nH2.5f PASSED — VALIDATION ONLY")
    print("No training. No test inference.")

if __name__ == "__main__":
    main()
