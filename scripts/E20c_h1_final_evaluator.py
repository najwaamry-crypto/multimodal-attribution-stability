#!/usr/bin/env python3
"""H1-v1 E20c: read-only preflight and explicitly gated final test evaluation.

Usage from project root:
  python scripts/E20c_h1_final_evaluator.py --preflight
  python scripts/E20c_h1_final_evaluator.py --run-test

Never edits frozen inputs; test outputs are confined to results/h1_e20_final_test_v1.
"""
import argparse
import hashlib
import json
from itertools import permutations
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from mamba_ssm import Mamba2
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
MODS = ("mri", "pet", "clinical")
ORDERS = tuple(permutations(MODS))
REF = MODS
REF_STR = "->".join(REF)
LABEL_MAP = {"CN": 0, "MCI": 1, "Dementia": 2}
FOLDERS = {
    "E01_fixed": "h1_e01_fixed_order",
    "E02_random": "h1_e02_random_order",
    "E08_invariant": "h1_e08_invariant",
    "E09_invariant_matched": "h1_e09_invariant_matched",
}
OUT = ROOT / "results/h1_e20_final_test_v1"


class MultimodalMamba(nn.Module):
    # Exact architecture from E10 / E12b.
    def __init__(self, cfg):
        super().__init__()
        m = cfg["model"]
        d = m["d_model"]
        self.projections = nn.ModuleDict({
            name: nn.Linear(dim, d)
            for name, dim in cfg["data"]["input_dims"].items()
        })
        self.mamba = Mamba2(
            d_model=d,
            d_state=m["d_state"],
            d_conv=m["d_conv"],
            expand=m["expand"],
            headdim=m["headdim"],
            use_mem_eff_path=False,
        )
        self.classifier = nn.Linear(d, 3)

    def forward(self, x, order):
        tokens = torch.stack([self.projections[m](x[m]) for m in order], dim=1)
        return self.classifier(self.mamba(tokens).mean(dim=1))


class InvariantFusion(nn.Module):
    # Exact architecture from E08 and E09; E09 has width 273.
    def __init__(self, cfg, matched=False):
        super().__init__()
        d = 273 if matched else cfg["model"]["d_model"]
        self.projections = nn.ModuleDict({
            m: nn.Sequential(
                nn.Linear(cfg["data"]["input_dims"][m], d), nn.ReLU()
            ) for m in MODS
        })
        self.classifier = nn.Sequential(
            nn.Linear(d, d), nn.ReLU(), nn.Linear(d, 3)
        )

    def forward(self, x, order):
        tokens = torch.stack([self.projections[m](x[m]) for m in order], dim=1)
        return self.classifier(tokens.mean(dim=1))


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def check_lock():
    lock_path = ROOT / "reports/h1_protocol_lock/frozen_manifest_v1.json"
    lock = json.loads(lock_path.read_text())
    assert lock["lock_version"] == "H1-v1"
    assert lock["test_evaluated"] is False
    assert lock["test_patients"] == 164
    assert lock["validation_patients"] == 82
    assert lock["ig_steps"] == 64
    assert lock["reference_order"] == REF_STR
    assert lock["analysis_plan"]["primary_prediction_metric"] == "mean paired probability TV"
    assert lock["analysis_plan"]["primary_explanation_metric"] == "signed modality-profile L1 shift"
    assert len(lock["files"]) == 23
    for relative, expected in lock["files"].items():
        path = ROOT / relative
        if not path.is_file() or sha256(path) != expected:
            raise RuntimeError(f"Frozen file missing or modified: {relative}")
    assert set(lock["seeds"]) == {7, 19, 123, 2026}
    return lock


def get_index(cfg):
    idx = pd.read_csv(ROOT / cfg["data"]["index"])
    assert len(idx) == 822 and idx["RID"].is_unique
    assert idx["split"].value_counts().to_dict() == {
        "train": 576, "val": 82, "test": 164
    }
    return idx


def make_model(name, cfg):
    if name.startswith("E0") and name in ("E01_fixed", "E02_random"):
        return MultimodalMamba(cfg)
    return InvariantFusion(cfg, matched=(name == "E09_invariant_matched"))


def load_model(name, seed, cfg, device):
    path = ROOT / "results/multiseed" / f"{FOLDERS[name]}_seed{seed}" / "best_model.pt"
    ckpt = torch.load(path, map_location="cpu", weights_only=True)
    if int(ckpt["seed"]) != int(seed):
        raise RuntimeError(f"Seed mismatch: {path}")
    model = make_model(name, cfg).to(device)
    model.load_state_dict(ckpt["model_state_dict"], strict=True)
    return model.eval()


def tensor_features(cfg, ids, device):
    with np.load(ROOT / cfg["data"]["embeddings"], allow_pickle=False) as z:
        x = {m: torch.tensor(z[m][ids].copy(), dtype=torch.float32, device=device)
             for m in MODS}
    assert len({v.shape[0] for v in x.values()}) == 1
    assert all(torch.isfinite(v).all().item() for v in x.values())
    return x


def preflight(lock, cfg, index, device):
    # Only validation inputs used here, NEVER test feature vectors or test labels.
    val_ids = np.flatnonzero(index["split"].eq("val").to_numpy())
    x = tensor_features(cfg, val_ids[:2], device)
    print("=== E20 PREFLIGHT (VALIDATION ONLY) ===", flush=True)
    for seed in lock["seeds"]:
        for name in FOLDERS:
            model = load_model(name, seed, cfg, device)
            with torch.no_grad():
                p = model(x, REF)
                assert p.shape == (2, 3) and torch.isfinite(p).all().item()
                if name.startswith(("E08", "E09")):
                    delta = max((model(x, order) - p).abs().max().item()
                                for order in ORDERS)
                    assert delta < 1e-5, (name, seed, delta)
            print(f"OK: {name}, seed={seed}", flush=True)
            del model
    print("E20 PREFLIGHT PASSED — TEST FEATURES/OUTCOMES NOT READ", flush=True)


def explain(model, sample, order, target, device, steps):
    # Exact midpoint IG from E12b, plus its original ablation convention.
    alpha = ((torch.arange(steps, device=device) + 0.5) / steps).view(steps, 1)
    interpolated = {
        m: (alpha * sample[m]).detach().requires_grad_(True)
        for m in MODS
    }
    logits = model(interpolated, order)
    gradients = torch.autograd.grad(
        logits[:, target].sum(), tuple(interpolated[m] for m in MODS)
    )
    attrs = {m: (sample[m][0] * gradients[j].mean(dim=0)).detach()
             for j, m in enumerate(MODS)}
    with torch.no_grad():
        original = model(sample, order)[0, target]
        zero = {m: torch.zeros_like(sample[m]) for m in MODS}
        baseline = model(zero, order)[0, target]
        ablation = {}
        for m in MODS:
            modified = dict(sample)
            modified[m] = torch.zeros_like(sample[m])
            ablation[m] = float((original - model(modified, order)[0, target]).item())
    signed = {m: float(attrs[m].sum().item()) for m in MODS}
    absolute = {m: float(attrs[m].abs().sum().item()) for m in MODS}
    delta = float((original - baseline).item())
    return signed, absolute, ablation, abs(sum(signed.values()) - delta), delta


def append_records(path, rows):
    if not rows:
        return
    frame = pd.DataFrame(rows)
    frame.to_csv(path, mode="a", index=False, header=not path.exists())


def completed_patients(path, expected_columns, allowed_ids, seeds):
    if not path.exists():
        return set()
    frame = pd.read_csv(path)
    assert set(frame.columns) == set(expected_columns), f"Unexpected schema: {path}"
    assert frame["row_index"].isin(allowed_ids).all()
    assert frame["seed"].isin(seeds).all()
    assert not frame.duplicated(["seed", "model", "row_index", "order"]).any()
    sizes = frame.groupby(["seed", "model", "row_index"])["order"].agg(["size", "nunique"])
    assert ((sizes["size"] == 6) & (sizes["nunique"] == 6)).all(), "Incomplete patient record"
    return set(zip(frame["seed"], frame["model"], frame["row_index"]))


def predict_and_explain(lock, cfg, index, device):
    test_ids = np.flatnonzero(index["split"].eq("test").to_numpy())
    assert len(test_ids) == 164
    assert set(index.loc[test_ids, "diagnosis"]).issubset(LABEL_MAP)
    y = index.loc[test_ids, "diagnosis"].map(LABEL_MAP).to_numpy(dtype=int)
    features = tensor_features(cfg, test_ids, device)
    pred_file = OUT / "predictions_per_order.csv"
    xai_file = OUT / "xai_per_order.csv"
    pred_cols = ["seed", "model", "row_index", "RID", "order", "target_class",
                 "true_class", "predicted_class", "predicted_class_unchanged",
                 "probability_TV", "p_CN", "p_MCI", "p_Dementia"]
    xai_cols = ["seed", "model", "row_index", "RID", "order", "target_class",
                "predicted_class_unchanged", "probability_TV",
                "completeness_error", "logit_difference"]
    for prefix in ("ig_signed", "ig_abs", "ablation_delta"):
        xai_cols.extend(f"{prefix}_{m}" for m in MODS)
    pred_done = completed_patients(pred_file, pred_cols, test_ids, lock["seeds"])
    xai_done = completed_patients(xai_file, xai_cols, test_ids, lock["seeds"])
    for seed in lock["seeds"]:
        for name in FOLDERS:
            model = load_model(name, seed, cfg, device)
            is_xai = name in ("E01_fixed", "E02_random")
            for j, idx in enumerate(test_ids):
                key = (seed, name, int(idx))
                need_pred = key not in pred_done
                need_xai = is_xai and key not in xai_done
                if not need_pred and not need_xai:
                    continue
                sample = {m: features[m][j:j + 1] for m in MODS}
                with torch.no_grad():
                    ref_prob = torch.softmax(model(sample, REF), dim=1)[0]
                    target = int(ref_prob.argmax().item())
                pred_rows, xai_rows = [], []
                for order in ORDERS:
                    with torch.no_grad():
                        prob = torch.softmax(model(sample, order), dim=1)[0]
                        tv = float((0.5 * (prob - ref_prob).abs().sum()).item())
                        pred = int(prob.argmax().item())
                        same = pred == target
                    common = dict(seed=int(seed), model=name, row_index=int(idx),
                                  RID=int(index.iloc[idx]["RID"]), order="->".join(order),
                                  target_class=target)
                    if need_pred:
                        pred_rows.append({**common, "true_class":int(y[j]),
                                          "predicted_class":pred,
                                          "predicted_class_unchanged":same,
                                          "probability_TV":tv,
                                          "p_CN":float(prob[0].item()),
                                          "p_MCI":float(prob[1].item()),
                                          "p_Dementia":float(prob[2].item())})
                    if need_xai:
                        signed, absolute, ablation, error, delta = explain(
                            model, sample, order, target, device, lock["ig_steps"])
                        row = {**common, "predicted_class_unchanged":same,
                               "probability_TV":tv, "completeness_error":error,
                               "logit_difference":delta}
                        for prefix, values in (("ig_signed",signed),("ig_abs",absolute),
                                               ("ablation_delta",ablation)):
                            for m in MODS:
                                row[f"{prefix}_{m}"] = values[m]
                        xai_rows.append(row)
                append_records(pred_file, pred_rows)
                append_records(xai_file, xai_rows)
            print(f"Completed {name}, seed={seed}", flush=True)
            del model
    expected_pred = len(lock["seeds"]) * len(FOLDERS) * 164 * 6
    expected_xai = len(lock["seeds"]) * 2 * 164 * 6
    pred = pd.read_csv(pred_file)
    xai = pd.read_csv(xai_file)
    assert len(pred) == expected_pred and len(xai) == expected_xai
    assert not pred.duplicated(["seed","model","row_index","order"]).any()
    assert not xai.duplicated(["seed","model","row_index","order"]).any()
    return pred, xai


def bootstrap_paired_diff(frame, metric, model_a="E01_fixed", model_b="E02_random"):
    paired = frame.pivot(index=["seed","row_index","order"], columns="model", values=metric)
    patient = (paired[model_b] - paired[model_a]).groupby(level="row_index").mean()
    assert len(patient) == 164
    values = patient.to_numpy()
    rng = np.random.default_rng(20261122)
    reps = values[rng.integers(0, 164, size=(10000,164))].mean(axis=1)
    lo, hi = np.percentile(reps, [2.5, 97.5])
    return {"metric":metric, "contrast":f"{model_b} minus {model_a}",
            "mean_paired_difference":float(values.mean()),
            "ci95_low":float(lo), "ci95_high":float(hi),
            "bootstrap_repetitions":10000, "cluster":"RID", "seeds":"fixed"}


def normalized_modality_profiles(frame, prefix, output_prefix, magnitude=False):
    """Match locked E13/E14 modality profiles exactly.

    Primary E14 signed IG: signed modality IG / sum(abs(signed modality IG)).
    Secondary E13 IG: abs(signed modality IG) / sum(abs(signed modality IG)).
    Secondary E13 ablation: abs(logit ablation) / sum(abs(logit ablation)).
    IMPORTANT: E13 does not use the within-modality sum of absolute IG features
    (ig_abs_*), and does not preserve the sign of the ablation delta.
    """
    cols = [f"{prefix}_{m}" for m in MODS]
    values = frame[cols].to_numpy(dtype=float)
    if magnitude:
        values = np.abs(values)
    denom = np.abs(values).sum(axis=1)
    if not np.isfinite(values).all() or not (denom > 1e-8).all():
        raise RuntimeError(f"Invalid {prefix} profile denominator; no metric redefinition after test")
    normalized = values / denom[:, None]
    for j, m in enumerate(MODS):
        frame[f"{output_prefix}_{m}"] = normalized[:, j]
    return frame


def profile_l1(frame, prefix, output_prefix, keys):
    """L1 shift from reference order; paired on seed/model/patient."""
    reference_columns = [f"{prefix}_{m}" for m in MODS]
    ref = frame[frame["order"] == REF_STR][keys + reference_columns].copy()
    if ref.duplicated(keys).any():
        raise RuntimeError("Duplicate reference-order records")
    ref = ref.rename(columns={f"{prefix}_{m}": f"ref_{output_prefix}_{m}" for m in MODS})
    merged = frame[frame["order"] != REF_STR].merge(
        ref, on=keys, how="inner", validate="many_to_one"
    )
    if len(merged) != len(frame[frame["order"] != REF_STR]):
        raise RuntimeError("Missing reference record for at least one permutation")
    merged[f"{output_prefix}_L1_shift"] = sum(
        (merged[f"{prefix}_{m}"] - merged[f"ref_{output_prefix}_{m}"]).abs()
        for m in MODS
    )
    return merged


def smoke_test_metrics():
    """Synthetic definitions check; does not read validation or test data."""
    data = []
    for model in ("E01_fixed", "E02_random"):
        for order, signed, absolute, ablation in (
            (REF_STR, (2., -1., 1.), (2., 1., 1.), (1., -1., 2.)),
            ("pet->mri->clinical", (1., -2., 1.), (1., 2., 1.), (-1., 1., 2.)),
        ):
            row = {"seed": 7, "model": model, "row_index": 0, "order": order}
            for prefix, values in (("ig_signed", signed), ("ig_abs", absolute),
                                   ("ablation_delta", ablation)):
                row.update({f"{prefix}_{m}": value for m, value in zip(MODS, values)})
            data.append(row)
    frame = pd.DataFrame(data)
    for input_prefix, profile_prefix, magnitude, expected_shift in (
        ("ig_signed", "signed_profile", False, 0.5),
        ("ig_signed", "abs_profile", True, 0.5),
        ("ablation_delta", "ablation_profile", True, 0.0),
    ):
        normalized_modality_profiles(frame, input_prefix, profile_prefix, magnitude=magnitude)
        comparisons = profile_l1(frame, profile_prefix, profile_prefix,
                                 ["seed", "model", "row_index"])
        assert len(comparisons) == 2
        assert np.allclose(comparisons[f"{profile_prefix}_L1_shift"], expected_shift)
    # Stronger E13 regression guard: ig_abs may differ from abs(ig_signed).
    example = pd.DataFrame([{
        "ig_signed_mri": -1., "ig_signed_pet": 2., "ig_signed_clinical": 1.,
        "ig_abs_mri": 5., "ig_abs_pet": 2., "ig_abs_clinical": 1.,
    }])
    normalized_modality_profiles(example, "ig_signed", "e13_ig", magnitude=True)
    assert np.allclose(
        example[[f"e13_ig_{m}" for m in MODS]].iloc[0].to_numpy(),
        np.array([0.25, 0.5, 0.25]),
    )
    print("E20c SYNTHETIC METRIC CHECK PASSED (NO TEST DATA)", flush=True)


def analyze(lock, pred, xai):
    nonref = pred[pred["order"] != REF_STR].copy()
    nonref["stable_TV_002"] = ((nonref["predicted_class_unchanged"].astype(bool))
                                   & (nonref["probability_TV"] <= 0.02))
    pred_summary = nonref.groupby("model").agg(
        mean_TV=("probability_TV","mean"),
        class_agreement=("predicted_class_unchanged","mean"),
        stable_TV_002_rate=("stable_TV_002","mean"),
    ).reset_index()
    ref = pred[pred["order"] == REF_STR]
    quality = []
    for (name,seed), group in ref.groupby(["model","seed"]):
        assert len(group)==164 and group["true_class"].nunique()==3
        yy=group["true_class"].to_numpy(dtype=int)
        pp=group[["p_CN","p_MCI","p_Dementia"]].to_numpy(dtype=float)
        pr=pp.argmax(axis=1)
        quality.append({"model":name,"seed":int(seed),
                        "macro_auc":float(roc_auc_score(yy,pp,labels=[0,1,2],
                                                       multi_class="ovr",average="macro")),
                        "macro_f1":float(f1_score(yy,pr,average="macro",zero_division=0)),
                        "accuracy":float(accuracy_score(yy,pr))})
    quality=pd.DataFrame(quality)
    # Original E14 signed IG and original E13 magnitude profiles.
    full = xai.copy()
    keys = ["seed", "model", "row_index"]
    for input_prefix, profile_prefix, magnitude in (
        ("ig_signed", "signed_profile", False),   # E14 primary
        ("ig_signed", "abs_profile", True),     # E13 IG profile
        ("ablation_delta", "ablation_profile", True),  # E13 ablation profile
    ):
        normalized_modality_profiles(full, input_prefix, profile_prefix, magnitude=magnitude)

    x = profile_l1(full, "signed_profile", "signed", keys)
    abs_x = profile_l1(full, "abs_profile", "absolute_ig", keys)
    abl_x = profile_l1(full, "ablation_profile", "ablation", keys)
    join_cols = keys + ["order"]
    x = x.merge(abs_x[join_cols + ["absolute_ig_L1_shift"]],
                on=join_cols, validate="one_to_one")
    x = x.merge(abl_x[join_cols + ["ablation_L1_shift"]],
                on=join_cols, validate="one_to_one")
    # E13 cross-method concordance (secondary): per-order IG vs ablation profiles.
    x["ig_ab_L1"] = sum(
        (x[f"abs_profile_{m}"] - x[f"ablation_profile_{m}"]).abs()
        for m in MODS
    )
    for prefix in ("abs_profile", "ablation_profile"):
        refcols = [f"ref_{prefix}_{m}" for m in MODS]
        curcols = [f"{prefix}_{m}" for m in MODS]
        label = "ig" if prefix == "abs_profile" else "ablation"
        x[f"{label}_top_changed"] = (
            np.array(MODS)[x[curcols].to_numpy().argmax(axis=1)] !=
            np.array(MODS)[x[refcols].to_numpy().argmax(axis=1)]
        )
    if len(x) != 4 * 2 * 164 * 5:
        raise RuntimeError("Wrong nonreference XAI comparison count")
    for m in MODS:
        a = x[f"ref_signed_{m}"]
        b = x[f"signed_profile_{m}"]
        x[f"flip_{m}"] = (a * b < 0) & (np.maximum(a.abs(), b.abs()) >= 0.05)
    x["any_sign_flip"] = x[[f"flip_{m}" for m in MODS]].any(axis=1)
    x["prediction_stable"]=(x["predicted_class_unchanged"].astype(bool)
                              & (x["probability_TV"]<=0.02))
    xai_summary=x.groupby("model").agg(
        mean_signed_L1=("signed_L1_shift","mean"),
        mean_absolute_ig_L1=("absolute_ig_L1_shift","mean"),
        mean_ig_ab_L1=("ig_ab_L1","mean"),
        ig_top_changed_rate=("ig_top_changed","mean"),
        ablation_top_changed_rate=("ablation_top_changed","mean"),
        mean_ablation_L1=("ablation_L1_shift","mean"),
        sign_flip_rate=("any_sign_flip","mean"),
        stable_rate=("prediction_stable","mean"),
        mean_completeness_error=("completeness_error","mean"),
    ).reset_index()
    paired = [
        bootstrap_paired_diff(nonref, "probability_TV"),
        bootstrap_paired_diff(x, "signed_L1_shift"),
        bootstrap_paired_diff(x, "absolute_ig_L1_shift"),
        bootstrap_paired_diff(x, "ablation_L1_shift"),
    ]
    pred_summary.to_csv(OUT/"prediction_stability_summary.csv",index=False)
    quality.to_csv(OUT/"reference_prediction_quality_per_seed.csv",index=False)
    xai_summary.to_csv(OUT/"signed_xai_stability_summary.csv",index=False)
    x.to_csv(OUT/"xai_permutation_pairs_all_metrics.csv",index=False)
    pd.DataFrame(paired).to_csv(OUT/"primary_paired_bootstrap.csv",index=False)
    print("\n=== FINAL TEST SUMMARY ===")
    print(pred_summary.to_string(index=False))
    print("\n"+xai_summary.to_string(index=False))
    print("\n"+pd.DataFrame(paired).to_string(index=False))
    print("E20 TEST RESULTS SAVED; NO RETUNING PERMITTED")


def main():
    parser=argparse.ArgumentParser()
    mode=parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--preflight",action="store_true",help="validation-only model/lock check")
    mode.add_argument("--run-test",action="store_true",help="explicit final test evaluation")
    args=parser.parse_args()
    lock=check_lock()
    cfg=json.loads((ROOT/"configs/pilot_h1_v1.json").read_text())
    index=get_index(cfg)
    assert torch.cuda.is_available(), "CUDA GPU required"
    device=torch.device("cuda")
    if args.preflight:
        smoke_test_metrics()
        preflight(lock,cfg,index,device)
        return
    if not (ROOT/"reports/h1_provenance_audit/E17_provenance_addendum_v1.md").is_file():
        raise RuntimeError("E17 provenance report is missing")
    if OUT.exists() and any(OUT.glob("*summary*.csv")):
        raise RuntimeError("Final test summaries already exist; refusing repeat evaluation")
    OUT.mkdir(parents=True,exist_ok=True)
    pred,xai=predict_and_explain(lock,cfg,index,device)
    analyze(lock,pred,xai)


if __name__=="__main__":
    main()
