#!/usr/bin/env python3
"""E23b: postprocess the ONE already-executed H1 final test.

This is a post-hoc SOFTWARE BUG FIX only. It must not run inference or modify
frozen models, the locked evaluator, or already-generated per-order results.

Usage: python scripts/E23b_postprocess_only.py
"""
import hashlib
import os
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'results/h1_e20_final_test_v1'
MODS = ('mri', 'pet', 'clinical')
REF = 'mri->pet->clinical'
MODELS = ('E01_fixed', 'E02_random', 'E08_invariant', 'E09_invariant_matched')
SEEDS = (123, 2026, 7, 19)
EVALUATOR_HASH = 'feeadf98f72cd212c210cfd549eaae9763da2ccaf3b7c1cb4ef1296f13245681'
FROZEN_MANIFEST_HASH = os.environ.get("H1_FROZEN_MANIFEST_SHA256")
if not FROZEN_MANIFEST_HASH:
    raise RuntimeError("Historical verification requires the original private H1_FROZEN_MANIFEST_SHA256 pin.")


def sha256(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(4 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def verify_provenance():
    lock_path = ROOT / 'reports/h1_protocol_lock/E21_final_evaluator_lock.json'
    lock = json.loads(lock_path.read_text())
    evaluator = ROOT / lock['evaluator']
    manifest = ROOT / 'reports/h1_protocol_lock/frozen_manifest_v1.json'
    if (lock['evaluator_sha256'] != EVALUATOR_HASH or
            sha256(evaluator) != EVALUATOR_HASH or
            lock['frozen_manifest_sha256'] != FROZEN_MANIFEST_HASH or
            sha256(manifest) != FROZEN_MANIFEST_HASH):
        raise RuntimeError('Locked evaluator / frozen manifest integrity mismatch')
    m = json.loads(manifest.read_text())
    if (m['test_patients'] != 164 or m['ig_steps'] != 64 or
            set(m['seeds']) != set(SEEDS)):
        raise RuntimeError('Frozen protocol mismatch')
    for relpath, digest in m['files'].items():
        if sha256(ROOT / relpath) != digest:
            raise RuntimeError(f'Frozen input changed: {relpath}')


def load_complete_tables():
    pred_path = OUT / 'predictions_per_order.csv'
    xai_path = OUT / 'xai_per_order.csv'
    if not pred_path.is_file() or not xai_path.is_file():
        raise FileNotFoundError('Original E23 prediction/XAI CSV missing. Do not rerun test.')
    pred = pd.read_csv(pred_path)
    xai = pd.read_csv(xai_path)
    if len(pred) != 4 * 4 * 164 * 6 or len(xai) != 4 * 2 * 164 * 6:
        raise RuntimeError(f'Incomplete E23 outputs: pred={len(pred)}, xai={len(xai)}')
    key = ['seed', 'model', 'row_index', 'order']
    for label, df in (('pred', pred), ('xai', xai)):
        if df.duplicated(key).any():
            raise RuntimeError(f'Duplicate rows in {label}')
        if df['row_index'].nunique() != 164:
            raise RuntimeError(f'Wrong test subject count in {label}')
        if set(df['seed']) != set(SEEDS):
            raise RuntimeError(f'Seeds mismatch in {label}')
        expected_models = set(MODELS if label == 'pred' else MODELS[:2])
        if set(df['model']) != expected_models:
            raise RuntimeError(f'Models mismatch in {label}')
        if df.groupby(['seed', 'model', 'row_index'])['order'].nunique().ne(6).any():
            raise RuntimeError(f'Missing permutation in {label}')
    if not pred.groupby('row_index')['RID'].nunique().eq(1).all():
        raise RuntimeError('Patient identity inconsistent in predictions')
    if not pred.groupby('row_index')['true_class'].nunique().eq(1).all():
        raise RuntimeError('Labels inconsistent across predictions')
    return pred, xai, pred_path, xai_path


def normalize_profiles(frame, input_prefix, output_prefix, magnitude=False):
    cols = [f'{input_prefix}_{m}' for m in MODS]
    values = frame[cols].to_numpy(dtype=float)
    if magnitude:
        values = np.abs(values)
    denom = np.abs(values).sum(axis=1)
    if not np.isfinite(values).all() or not (denom > 1e-8).all():
        raise RuntimeError(f'Invalid {input_prefix} denominators; preserve original CSV')
    norm = values / denom[:, None]
    for j, modality in enumerate(MODS):
        frame[f'{output_prefix}_{modality}'] = norm[:, j]


def profile_l1(frame, prefix, output_prefix, keys):
    cols = [f'{prefix}_{m}' for m in MODS]
    ref = frame.loc[frame['order'] == REF, keys + cols].copy()
    if ref.duplicated(keys).any():
        raise RuntimeError('Duplicate reference order')
    ref.rename(columns={f'{prefix}_{m}': f'ref_{output_prefix}_{m}' for m in MODS}, inplace=True)
    nonref = frame[frame['order'] != REF]
    merged = nonref.merge(ref, on=keys, how='inner', validate='many_to_one')
    if len(merged) != len(nonref):
        raise RuntimeError('Missing reference for one or more permutations')
    merged[f'{output_prefix}_L1_shift'] = sum(
        (merged[f'{prefix}_{m}'] - merged[f'ref_{output_prefix}_{m}']).abs()
        for m in MODS
    )
    return merged


def bootstrap_paired_diff(frame, metric):
    pivot = frame.pivot(index=['seed', 'row_index', 'order'], columns='model', values=metric)
    patient = (pivot['E02_random'] - pivot['E01_fixed']).groupby(level='row_index').mean()
    if len(patient) != 164 or not np.isfinite(patient.to_numpy()).all():
        raise RuntimeError(f'Invalid patient-level pairing for {metric}')
    values = patient.to_numpy()
    rng = np.random.default_rng(20261122)
    boot = values[rng.integers(0, 164, size=(10000, 164))].mean(axis=1)
    lo, hi = np.percentile(boot, [2.5, 97.5])
    return dict(metric=metric, contrast='E02_random minus E01_fixed',
                mean_paired_difference=float(values.mean()),
                ci95_low=float(lo), ci95_high=float(hi),
                bootstrap_repetitions=10000, cluster='RID', seeds='fixed')


def main():
    print('=== E23b RECOVERY — POSTPROCESS ONLY; NO MODEL INFERENCE ===', flush=True)
    verify_provenance()
    pred, xai, pred_path, xai_path = load_complete_tables()
    print('Original CSV records verified:', len(pred), 'predictions;', len(xai), 'XAI')

    # Do not overwrite existing outputs. Should a prior attempt exist, inspect manually.
    output_names = ('prediction_stability_summary.csv',
                    'reference_prediction_quality_per_seed.csv',
                    'signed_xai_stability_summary.csv',
                    'xai_permutation_pairs_all_metrics.csv',
                    'primary_paired_bootstrap.csv',
                    'E23b_recovery_manifest.json')
    existing = [name for name in output_names if (OUT / name).exists()]
    if existing:
        raise FileExistsError(f'Analysis output exists: {existing}; no overwrite performed')

    nonref = pred[pred['order'] != REF].copy()
    nonref['stable_TV_002'] = (nonref['predicted_class_unchanged'].astype(bool)
                               & (nonref['probability_TV'] <= 0.02))
    pred_summary = nonref.groupby('model').agg(
        mean_TV=('probability_TV', 'mean'),
        class_agreement=('predicted_class_unchanged', 'mean'),
        stable_TV_002_rate=('stable_TV_002', 'mean'),
    ).reset_index()

    reference = pred[pred['order'] == REF]
    quality = []
    for (name, seed), group in reference.groupby(['model', 'seed']):
        if len(group) != 164 or group['true_class'].nunique() != 3:
            raise RuntimeError('Wrong reference group')
        yy = group['true_class'].to_numpy(dtype=int)
        pp = group[['p_CN', 'p_MCI', 'p_Dementia']].to_numpy(dtype=float)
        predictions = pp.argmax(axis=1)
        quality.append({
            'model': name, 'seed': int(seed),
            'macro_auc': float(roc_auc_score(yy, pp, labels=[0, 1, 2],
                                            multi_class='ovr', average='macro')),
            'macro_f1': float(f1_score(yy, predictions, average='macro', zero_division=0)),
            'accuracy': float(accuracy_score(yy, predictions)),
        })
    quality = pd.DataFrame(quality)

    full = xai.copy()
    keys = ['seed', 'model', 'row_index']
    normalize_profiles(full, 'ig_signed', 'signed_profile', magnitude=False)
    normalize_profiles(full, 'ig_signed', 'abs_profile', magnitude=True)
    normalize_profiles(full, 'ablation_delta', 'ablation_profile', magnitude=True)
    x = profile_l1(full, 'signed_profile', 'signed', keys)
    abs_x = profile_l1(full, 'abs_profile', 'absolute_ig', keys)
    abl_x = profile_l1(full, 'ablation_profile', 'ablation', keys)
    join_cols = keys + ['order']

    # BUG FIX: keep both reference profiles during merges. The locked E20c
    # mistakenly merged only the two L1 scalars; it later accessed these refs.
    x = x.merge(abs_x[join_cols + ['absolute_ig_L1_shift'] +
                          [f'ref_absolute_ig_{m}' for m in MODS]],
                on=join_cols, validate='one_to_one')
    x = x.merge(abl_x[join_cols + ['ablation_L1_shift'] +
                          [f'ref_ablation_{m}' for m in MODS]],
                on=join_cols, validate='one_to_one')
    x['ig_ab_L1'] = sum((x[f'abs_profile_{m}'] - x[f'ablation_profile_{m}']).abs()
                          for m in MODS)
    for prefix, reference_prefix, label in (
        ('abs_profile', 'ref_absolute_ig', 'ig'),
        ('ablation_profile', 'ref_ablation', 'ablation'),
    ):
        current = [f'{prefix}_{m}' for m in MODS]
        reference_cols = [f'{reference_prefix}_{m}' for m in MODS]
        x[f'{label}_top_changed'] = (
            np.array(MODS)[x[current].to_numpy().argmax(axis=1)] !=
            np.array(MODS)[x[reference_cols].to_numpy().argmax(axis=1)]
        )
    if len(x) != 4 * 2 * 164 * 5:
        raise RuntimeError('Wrong XAI comparison count')
    for modality in MODS:
        a = x[f'ref_signed_{modality}']
        b = x[f'signed_profile_{modality}']
        x[f'flip_{modality}'] = (a * b < 0) & (np.maximum(a.abs(), b.abs()) >= 0.05)
    x['any_sign_flip'] = x[[f'flip_{m}' for m in MODS]].any(axis=1)
    x['prediction_stable'] = (x['predicted_class_unchanged'].astype(bool)
                              & (x['probability_TV'] <= 0.02))
    xai_summary = x.groupby('model').agg(
        mean_signed_L1=('signed_L1_shift', 'mean'),
        mean_absolute_ig_L1=('absolute_ig_L1_shift', 'mean'),
        mean_ig_ab_L1=('ig_ab_L1', 'mean'),
        ig_top_changed_rate=('ig_top_changed', 'mean'),
        ablation_top_changed_rate=('ablation_top_changed', 'mean'),
        mean_ablation_L1=('ablation_L1_shift', 'mean'),
        sign_flip_rate=('any_sign_flip', 'mean'),
        stable_rate=('prediction_stable', 'mean'),
        mean_completeness_error=('completeness_error', 'mean'),
    ).reset_index()
    paired = pd.DataFrame([
        bootstrap_paired_diff(nonref, 'probability_TV'),
        bootstrap_paired_diff(x, 'signed_L1_shift'),
        bootstrap_paired_diff(x, 'absolute_ig_L1_shift'),
        bootstrap_paired_diff(x, 'ablation_L1_shift'),
    ])

    # Preserve all original predictions and attributions exactly as generated.
    original_hashes = {str(p.relative_to(ROOT)): sha256(p) for p in (pred_path, xai_path)}
    outputs = {
        'prediction_stability_summary.csv': pred_summary,
        'reference_prediction_quality_per_seed.csv': quality,
        'signed_xai_stability_summary.csv': xai_summary,
        'xai_permutation_pairs_all_metrics.csv': x,
        'primary_paired_bootstrap.csv': paired,
    }
    for filename, frame in outputs.items():
        frame.to_csv(OUT / filename, index=False, mode='x')
    provenance = {
        'event': 'E23b postprocessing-only recovery after E23 KeyError',
        'bug': 'missing reference absolute IG and ablation profile columns in intermediate merge',
        'models_rerun': False,
        'inference_rerun': False,
        'locked_evaluator_sha256': EVALUATOR_HASH,
        'frozen_manifest_sha256': FROZEN_MANIFEST_HASH,
        'original_per_order_csv_sha256': original_hashes,
        'analysis_script': 'scripts/E23b_postprocess_only.py',
        'analysis_script_sha256': sha256(Path(__file__)),
        'written_files': {name: sha256(OUT / name) for name in outputs},
    }
    (OUT / 'E23b_recovery_manifest.json').write_text(json.dumps(provenance, indent=2) + '\n')
    print('\n=== FINAL TEST SUMMARY (RECOVERED FROM EXISTING CSV ONLY) ===')
    print(pred_summary.to_string(index=False))
    print('\n' + xai_summary.to_string(index=False))
    print('\n' + paired.to_string(index=False))
    print('\nE23b PASSED — ANALYSIS RECOVERED; NO MODEL RERUN')


if __name__ == '__main__':
    main()
