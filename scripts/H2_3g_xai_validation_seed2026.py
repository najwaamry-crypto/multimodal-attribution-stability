import importlib.util
import itertools
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/h2_xai_validation_seed2026_v1"
CFG = ROOT / "configs/pilot_h1_v1.json"
PRED = ROOT / "results/h2_six_model_validation_v1/validation_all_six_models_per_order.csv"

SEED = 2026
STEPS = 64
EPS = 1e-8
MODS = ("mri", "pet", "clinical")
ORDERS = list(itertools.permutations(MODS))
REF = "->".join(MODS)
PROBS = ["p_CN", "p_MCI", "p_Dementia"]

MODELS = (
    "E01_fixed",
    "E02_random",
    "E08_invariant",
    "E09_invariant_matched",
    "T01_positional",
    "T02_no_position",
)

def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module

def signed_profile(values):
    denominator = sum(abs(v) for v in values)
    if denominator <= EPS:
        return None
    return np.asarray(values, dtype=float) / denominator

def model_for(name, cfg, h1, h2, device):
    if name.startswith("T"):
        model = h2.TransformerFusion(
            positional=(name == "T01_positional")
        ).to(device)
        ckpt = torch.load(
            ROOT / "results/h2_transformer_validation_v1"
            / f"{name}_seed{SEED}.pt",
            map_location="cpu",
            weights_only=True,
        )
        assert int(ckpt["seed"]) == SEED
        model.load_state_dict(ckpt["model_state_dict"], strict=True)
        return model.eval()

    return h1.load_model(name, SEED, cfg, device)

def main():
    assert not OUT.exists(), "Output exists; refusing to overwrite"
    assert PRED.is_file()

    h1 = load_module(
        "h1_e20c",
        ROOT / "scripts/E20c_h1_final_evaluator.py",
    )
    h2 = load_module(
        "h2_transformer",
        ROOT / "scripts/H2_2f_train_transformers.py",
    )
    cfg = json.loads(CFG.read_text())
    index = h1.get_index(cfg)

    val_ids = np.where(index["split"].to_numpy() == "val")[0]
    assert len(val_ids) == 82

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )
    x = h1.tensor_features(cfg, val_ids, device)

    saved = pd.read_csv(PRED)
    saved = saved[saved["seed"] == SEED].copy()

    expected = len(MODELS) * 82 * 6
    assert len(saved) == expected
    assert not saved.duplicated(
        ["model", "seed", "RID", "order"]
    ).any()

    lookup = saved.set_index(["model", "RID", "order"])
    rows = []

    print("=== H2.3f XAI VALIDATION — SEED 123 ===", flush=True)
    print("Patients: 82 | Models: 6 | Orders: 6", flush=True)

    for name in MODELS:
        model = model_for(name, cfg, h1, h2, device)
        model_rows = []

        for j, row_id in enumerate(val_ids):
            rid = int(index.iloc[row_id]["RID"])
            sample = {
                m: x[m][j:j+1]
                for m in MODS
            }

            with torch.no_grad():
                target = int(model(sample, MODS).argmax(dim=1).item())

            records = []

            for order in ORDERS:
                order_text = "->".join(order)

                with torch.no_grad():
                    p = model(sample, order).softmax(dim=-1)
                    p = p[0].detach().cpu().numpy()

                previous = lookup.loc[(name, rid, order_text)]
                expected_p = previous[PROBS].to_numpy(dtype=float)

                assert np.allclose(
                    p, expected_p, atol=1e-5, rtol=0
                ), f"Prediction mismatch: {name}, {order}"

                signed, absolute, ablation, error, delta = h1.explain(
                    model=model,
                    sample=sample,
                    order=order,
                    target=target,
                    device=device,
                    steps=STEPS,
                )

                vals = [signed[m] for m in MODS]
                profile = signed_profile(vals)

                assert np.isfinite(vals).all()
                assert np.isfinite(error)
                assert np.isfinite(delta)

                records.append({
                    "model": name,
                    "seed": SEED,
                    "RID": rid,
                    "order": order_text,
                    "target_class": target,
                    "ig_signed_mri": signed["mri"],
                    "ig_signed_pet": signed["pet"],
                    "ig_signed_clinical": signed["clinical"],
                    "ig_abs_mri": absolute["mri"],
                    "ig_abs_pet": absolute["pet"],
                    "ig_abs_clinical": absolute["clinical"],
                    "ablation_delta_mri": ablation["mri"],
                    "ablation_delta_pet": ablation["pet"],
                    "ablation_delta_clinical": ablation["clinical"],
                    "completeness_error": error,
                    "logit_difference": delta,
                    "signed_denominator": sum(abs(v) for v in vals),
                    "near_zero_profile": profile is None,
                    "_profile": profile,
                })

            ref_profile = records[0]["_profile"]

            for record in records:
                p = record.pop("_profile")

                record["signed_ig_L1"] = (
                    float(np.abs(p - ref_profile).sum())
                    if p is not None and ref_profile is not None
                    else np.nan
                )
                model_rows.append(record)

        assert len(model_rows) == 82 * 6
        rows.extend(model_rows)

        frame = pd.DataFrame(model_rows)
        alt = frame[frame["order"] != REF]
        valid = alt["signed_ig_L1"].notna()

        print(
            f"{name:24s} "
            f"mean_signed_IG_L1={alt['signed_ig_L1'].mean():.6f} "
            f"near_zero_rows={frame['near_zero_profile'].sum()} "
            f"valid_pairs={int(valid.sum())}/{len(alt)} "
            f"max_completeness={frame['completeness_error'].max():.6f}",
            flush=True,
        )

        del model

    result = pd.DataFrame(rows)

    assert len(result) == expected
    assert not result.duplicated(
        ["model", "seed", "RID", "order"]
    ).any()

    summary = (
        result[result["order"] != REF]
        .groupby("model")
        .agg(
            mean_signed_IG_L1=("signed_ig_L1", "mean"),
            valid_pairs=("signed_ig_L1", "count"),
            near_zero_rows=("near_zero_profile", "sum"),
            max_completeness_error=("completeness_error", "max"),
        )
        .reset_index()
    )

    for name in (
        "E08_invariant",
        "E09_invariant_matched",
        "T02_no_position",
    ):
        values = result.loc[
            (result["model"] == name) &
            (result["order"] != REF),
            "signed_ig_L1",
        ].dropna()
        assert len(values) > 0
        assert values.max() < 1e-4, (
            f"Attribution invariance failure: {name}"
        )

    OUT.mkdir(parents=True, exist_ok=False)
    result.to_csv(OUT / "xai_per_order.csv", index=False)
    summary.to_csv(OUT / "xai_summary.csv", index=False)

    (OUT / "protocol.json").write_text(
        json.dumps({
            "experiment": "H2.3f",
            "scope": "validation_only_exploratory",
            "seed": SEED,
            "patients": 82,
            "models": list(MODELS),
            "orders": 6,
            "ig_steps": STEPS,
            "ig_rule": "midpoint",
            "baseline": "zero_embedding",
            "target": "reference_order_predicted_logit",
            "signed_profile_denominator_threshold": EPS,
            "near_zero_policy": "retain_raw_mark_normalized_nan",
            "test_used": False,
            "training_performed": False,
        }, indent=2),
        encoding="utf-8",
    )

    print("\n=== H2.3f SUMMARY ===")
    print(summary.to_string(index=False))
    print("\nH2.3f PASSED — VALIDATION ONLY")
    print("Output:", OUT)

if __name__ == "__main__":
    main()
