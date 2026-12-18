from pathlib import Path
import importlib.util
import json
import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/a5_6_gi_ablation_v1"
H3 = ROOT / "results/h3_1_ig_ablation_v1/ig_ablation_per_order.csv"

MODS = ("mri", "pet", "clinical")
ORDER = MODS
REF = "->".join(ORDER)
SEEDS = (7, 19, 123, 2026)

MODELS = (
    "E01_fixed",
    "E02_random",
    "E08_invariant",
    "E09_invariant_matched",
    "T01_positional",
    "T02_no_position",
)

EPS = 1e-8

def import_file(name, path):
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
        weights_only=True,
    )
    assert int(ckpt["seed"]) == seed
    model.load_state_dict(
        ckpt["model_state_dict"], strict=True
    )
    return model.eval()

def gi_values(model, sample, target):
    inputs = {
        m: sample[m].detach().clone().requires_grad_(True)
        for m in MODS
    }

    logits = model(inputs, ORDER)

    grads = torch.autograd.grad(
        logits[0, target],
        [inputs[m] for m in MODS],
    )

    values = np.array([
        float((inputs[m].detach() *g).sum().item())
        for m, g in zip(MODS, grads)
    ], dtype=float)

    assert np.isfinite(values).all()
    return values

def compare(values, ablation):
    av = np.abs(values)
    aa = np.abs(ablation)

    valid = (
        av.sum() > EPS and aa.sum() > EPS
    )

    if not valid:
        return np.nan, np.nan, np.nan

    top1 = float(av.argmax() == aa.argmax())

    profile_l1 = float(np.abs(
        av / av.sum() - aa / aa.sum()
    ).sum())

    mask = (av > EPS) & (aa > EPS)
    sign = (
        float(np.mean(
            np.sign(values[mask])
            == np.sign(ablation[mask])
        ))
        if mask.any()
        else np.nan
    )

    return top1, profile_l1, sign

def main():
    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    h1 = import_file(
        "h1_a56",
        ROOT / "scripts/E20c_h1_final_evaluator.py"
    )
    h2 = import_file(
        "h2_a56",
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

    features = h1.tensor_features(
        cfg, val_ids, device
    )

    # H3.1 existing file: use the same patient-level
    # ablation effects and target classes.
    audit = pd.read_csv(H3)
    audit = audit[audit["order"] == REF].copy()

    assert len(audit) == 6 * 4 * 82
    assert not audit.duplicated(
        ["model", "seed", "RID"]
    ).any()

    # Load original IG + ablation values from H2.
    original = {}
    for seed in SEEDS:
        path = (
            ROOT / "results"
            / f"h2_xai_validation_seed{seed}_v1"
            / "xai_per_order.csv"
        )
        frame = pd.read_csv(path)
        frame = frame[
            (frame["seed"] == seed)
            & (frame["order"] == REF)
        ]
        assert len(frame) == 6 * 82
        original[seed] = frame.set_index(
            ["model", "RID"]
        )

    protocol = {
        "experiment": "A5.6",
        "scope": "validation_only",
        "models": list(MODELS),
        "seeds": list(SEEDS),
        "patients": 82,
        "reference_order": REF,
        "target": "H2 reference predicted class",
        "GI": "signed gradient times input modality sum",
        "IG": "existing H2 zero-baseline signed IG",
        "ablation": "existing H2 zero-modality ablation",
        "training": False,
        "test_used": False,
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

    print("=== A5.6 GI VS IG ABLATION AGREEMENT ===")
    print("Device:", device)

    for seed in SEEDS:
        lookup = original[seed]

        for name in MODELS:
            dest = OUT / f"{name}_seed{seed}.csv"

            if dest.exists():
                old = pd.read_csv(dest)
                assert len(old) == 82
                assert old["RID"].nunique() == 82
                assert set(old["model"]) == {name}
                assert set(old["seed"]) == {seed}
                print(f"SKIP {name} seed={seed}")
                continue

            model = load_model(
                name, seed, cfg, h1, h2, device
            )

            rows = []

            for j, row_id in enumerate(val_ids):
                rid = int(index.iloc[row_id]["RID"])
                record = lookup.loc[(name, rid)]
                target = int(record["target_class"])

                sample = {
                    m: features[m][j:j+1]
                    for m in MODS
                }

                gi = gi_values(model, sample, target)

                ig = np.array([
                    float(record[f"ig_signed_{m}"])
                    for m in MODS
                ])

                ablation = np.array([
                    float(record[f"ablation_delta_{m}"])
                    for m in MODS
                ])

                gi_metrics = compare(gi, ablation)
                ig_metrics = compare(ig, ablation)

                # Verify IG agreement against the
                # previously locked H3.1 audit.
                previous = audit[
                    (audit["model"] == name)
                    & (audit["seed"] == seed)
                    & (audit["RID"] == rid)
                ]
                assert len(previous) == 1

                assert np.isclose(
                    ig_metrics[0],
                    float(previous.iloc[0]["top1_agreement"]),
                    atol=1e-8,
                    equal_nan=True,
                )

                assert np.isclose(
                    ig_metrics[1],
                    float(previous.iloc[0]["profile_L1"]),
                    atol=1e-6,
                    equal_nan=True,
                )

                rows.append({
                    "model": name,
                    "seed": seed,
                    "RID": rid,
                    "target_class": target,
                    "gi_top1": gi_metrics[0],
                    "ig_top1": ig_metrics[0],
                    "gi_profile_L1": gi_metrics[1],
                    "ig_profile_L1": ig_metrics[1],
                    "gi_sign": gi_metrics[2],
                    "ig_sign": ig_metrics[2],
                    "gi_abs_sum": float(np.abs(gi).sum()),
                })

            frame = pd.DataFrame(rows)
            assert len(frame) == 82
            assert frame["RID"].is_unique

            temp = dest.with_suffix(".csv.tmp")
            frame.to_csv(temp, index=False)
            temp.replace(dest)

            print(
                f"COMPLETED {name:24s} seed={seed} "
                f"GI_top1={frame['gi_top1'].mean():.4f} "
                f"IG_top1={frame['ig_top1'].mean():.4f}",
                flush=True,
            )

            del model

    data = pd.concat([
        pd.read_csv(OUT / f"{name}_seed{seed}.csv")
        for seed in SEEDS
        for name in MODELS
    ], ignore_index=True)

    assert len(data) == 6 * 4 * 82

    per_seed = (
        data.groupby(["model", "seed"])
        .agg(
            GI_top1=("gi_top1", "mean"),
            IG_top1=("ig_top1", "mean"),
            GI_L1=("gi_profile_L1", "mean"),
            IG_L1=("ig_profile_L1", "mean"),
            GI_sign=("gi_sign", "mean"),
            IG_sign=("ig_sign", "mean"),
        )
        .reset_index()
    )

    summary = per_seed.groupby("model").agg(
        GI_top1=("GI_top1", "mean"),
        IG_top1=("IG_top1", "mean"),
        GI_L1=("GI_L1", "mean"),
        IG_L1=("IG_L1", "mean"),
        GI_sign=("GI_sign", "mean"),
        IG_sign=("IG_sign", "mean"),
    )

    per_seed.to_csv(
        OUT / "per_seed_summary.csv", index=False
    )
    summary.to_csv(
        OUT / "four_seed_summary.csv"
    )

    print("\n=== A5.6 FOUR-SEED GI VS IG SUMMARY ===")
    print(summary.round(6).to_string())

    print("\nA5.6 PASSED — VALIDATION ONLY")
    print("No training, no test evaluation")
    print("Output:", OUT)

if __name__ == "__main__":
    main()
