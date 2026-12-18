import importlib.util
import itertools
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/h2_six_model_validation_v1"
CFG = ROOT / "configs/pilot_h1_v1.json"
EVALUATOR = ROOT / "scripts/E20c_h1_final_evaluator.py"
TRANSFORMER_CSV = (
    ROOT / "results/h2_transformer_validation_v1"
    / "validation_per_order.csv"
)

SEEDS = (7, 19, 123, 2026)
MODS = ("mri", "pet", "clinical")
REF = "->".join(MODS)
ORDERS = ["->".join(x) for x in itertools.permutations(MODS)]
PROBS = ["p_CN", "p_MCI", "p_Dementia"]
KEYS = ["model", "seed", "RID"]

H1_MODELS = {
    "E01_fixed": "h1_e01_fixed_order",
    "E02_random": "h1_e02_random_order",
    "E08_invariant": "h1_e08_invariant",
    "E09_invariant_matched": "h1_e09_invariant_matched",
}

assert not OUT.exists(), (
    "Output directory already exists. Refusing to overwrite."
)

# Import original H1 model definitions without running main().
spec = importlib.util.spec_from_file_location(
    "h1_e20c_readonly", EVALUATOR
)
h1 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(h1)

cfg = json.loads(CFG.read_text())
index = h1.get_index(cfg)

val_ids = np.where(index["split"].to_numpy() == "val")[0]
assert len(val_ids) == 82

val = index.iloc[val_ids].copy()
assert val["RID"].is_unique
assert set(val["diagnosis"]) == set(h1.LABEL_MAP)

rids = val["RID"].to_numpy(dtype=int)
y = val["diagnosis"].map(h1.LABEL_MAP).to_numpy(dtype=int)
truth = dict(zip(rids, y))

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)
x = h1.tensor_features(cfg, val_ids, device)

def calculate_metrics(labels, probs):
    preds = probs.argmax(axis=1)
    return {
        "macro_auc": float(roc_auc_score(
            labels, probs, labels=[0, 1, 2],
            multi_class="ovr", average="macro"
        )),
        "macro_f1": float(f1_score(
            labels, preds, average="macro",
            zero_division=0
        )),
        "accuracy": float(accuracy_score(labels, preds)),
    }

records = []
print("=== H2.2n H1 VALIDATION RE-EVALUATION ===")

for name, folder in H1_MODELS.items():
    for seed in SEEDS:
        model = h1.load_model(name, seed, cfg, device)
        results_by_order = {}

        with torch.inference_mode():
            for order_tuple in itertools.permutations(MODS):
                order = "->".join(order_tuple)
                probs = model(
                    x, order_tuple
                ).softmax(dim=-1).cpu().numpy()

                assert probs.shape == (82, 3)
                assert np.isfinite(probs).all()
                assert np.allclose(
                    probs.sum(axis=1), 1, atol=1e-5
                )

                results_by_order[order] = probs

        # Critical reproduction check:
        # compare each of the 6 orders with original H1 validation.
        original = pd.read_csv(
            ROOT / "results/multiseed"
            / f"{folder}_seed{seed}"
            / "validation_permutations.csv"
        )

        assert len(original) == 6
        assert set(original["order"]) == set(ORDERS)

        for order in ORDERS:
            metrics = calculate_metrics(
                y, results_by_order[order]
            )
            previous = original.loc[
                original["order"] == order
            ].iloc[0]

            for metric in ("macro_auc", "macro_f1", "accuracy"):
                if not np.isclose(
                    metrics[metric],
                    float(previous[metric]),
                    atol=1e-4, rtol=0
                ):
                    raise RuntimeError(
                        f"H1 reproduction mismatch: "
                        f"{name} seed={seed} "
                        f"order={order} {metric}: "
                        f"new={metrics[metric]:.8f}, "
                        f"old={previous[metric]:.8f}"
                    )

        ref_probs = results_by_order[REF]

        for order in ORDERS:
            probs = results_by_order[order]
            tv = 0.5 * np.abs(
                probs - ref_probs
            ).sum(axis=1)

            for j, rid in enumerate(rids):
                records.append({
                    "model": name,
                    "seed": seed,
                    "RID": int(rid),
                    "order": order,
                    "true_class": int(y[j]),
                    "probability_TV": float(tv[j]),
                    "p_CN": float(probs[j, 0]),
                    "p_MCI": float(probs[j, 1]),
                    "p_Dementia": float(probs[j, 2]),
                })

        print(
            f"{name} seed={seed}: "
            "6/6 original validation metrics reproduced",
            flush=True
        )
        del model

# Existing Transformer predictions: no new inference.
transformers = pd.read_csv(TRANSFORMER_CSV)

assert set(transformers["model"]) == {
    "T01_positional", "T02_no_position"
}
assert set(transformers["seed"]) == set(SEEDS)
assert set(transformers["order"]) == set(ORDERS)
assert len(transformers) == 3936
assert not transformers.duplicated(
    KEYS + ["order"]
).any()

for (model, seed), group in transformers.groupby(
    ["model", "seed"]
):
    assert len(group) == 82 * 6
    assert set(group["RID"]) == set(rids)

    for row in group.itertuples(index=False):
        assert int(row.true_class) == truth[int(row.RID)]

records.extend(
    transformers[
        KEYS + ["order", "true_class",
                "probability_TV"] + PROBS
    ].to_dict("records")
)

all_predictions = pd.DataFrame(records)
assert len(all_predictions) == 6 * 4 * 82 * 6
assert not all_predictions.duplicated(
    KEYS + ["order"]
).any()

summary_rows = []

for (model, seed), group in all_predictions.groupby(
    ["model", "seed"]
):
    ref = group[group["order"] == REF].sort_values("RID")
    assert len(ref) == 82
    assert set(group["order"]) == set(ORDERS)

    labels = ref["true_class"].to_numpy(dtype=int)
    reference = ref[PROBS].to_numpy(dtype=float)
    reference_predictions = reference.argmax(axis=1)

    alternative = group[group["order"] != REF].copy()
    alternative["predicted"] = alternative[PROBS].to_numpy().argmax(axis=1)

    ref_classes = dict(zip(
        ref["RID"], reference_predictions
    ))

    alternative["class_agreement"] = (
        alternative["predicted"] ==
        alternative["RID"].map(ref_classes)
    )

    alternative["strict_stability"] = (
        alternative["class_agreement"] &
        (alternative["probability_TV"] <= 0.02)
    )

    # Recalculate TV from probabilities for consistency.
    ref_lookup = ref.set_index("RID")[PROBS]
    ref_for_alt = ref_lookup.loc[
        alternative["RID"]
    ].to_numpy(dtype=float)

    recomputed_tv = 0.5 * np.abs(
        alternative[PROBS].to_numpy(dtype=float)
        - ref_for_alt
    ).sum(axis=1)

    assert np.allclose(
        alternative["probability_TV"].to_numpy(),
        recomputed_tv,
        atol=1e-6,
        rtol=0
    ), f"TV mismatch: {model}, seed={seed}"

    summary_rows.append({
        "model": model,
        "seed": int(seed),
        **calculate_metrics(labels, reference),
        "mean_TV": float(recomputed_tv.mean()),
        "class_agreement": float(
            alternative["class_agreement"].mean()
        ),
        "strict_stability": float(
            alternative["strict_stability"].mean()
        ),
    })

summary = pd.DataFrame(summary_rows)

assert len(summary) == 24
assert summary.groupby("model")["seed"].nunique().eq(4).all()

aggregate = summary.groupby("model")[
    ["macro_auc", "macro_f1", "accuracy",
     "mean_TV", "class_agreement", "strict_stability"]
].agg(["mean", "std"])

# Only create results after every validation passes.
OUT.mkdir(parents=True, exist_ok=False)

all_predictions.to_csv(
    OUT / "validation_all_six_models_per_order.csv",
    index=False
)
summary.to_csv(
    OUT / "validation_per_seed_summary.csv",
    index=False
)
aggregate.to_csv(
    OUT / "validation_comparison_summary.csv"
)

(OUT / "analysis_scope.json").write_text(
    json.dumps({
        "analysis": "H2.2n",
        "scope": "development_validation_only",
        "n_validation_patients": 82,
        "n_seeds": 4,
        "n_models": 6,
        "n_orders": 6,
        "h1_checkpoints_retrained": False,
        "h1_validation_inference": True,
        "transformers_inference": False,
        "test_inference": False,
        "h1_original_metrics_reproduced": True,
        "exploratory": True
    }, indent=2),
    encoding="utf-8"
)

print("\n=== SIX-MODEL VALIDATION COMPARISON ===")
print(aggregate.round(6).to_string())

print("\nH2.2n PASSED — VALIDATION ONLY")
print("Output:", OUT)
