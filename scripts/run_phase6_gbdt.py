"""Phase 6: 500 Hz Median Beat + J-Point / ST Feature Extraction & XGBoost (GBDT) Training.

Extracts 149 clinical features per record at 500 Hz (cached to data/processed/ for Phase 6.5 Fusion),
then trains and evaluates XGBoost classifiers on:
1. All 12 Leads (Clinical Upper Bound)
2. Wearable 3-Lead Subset (I, II, V2)
3. Smartwatch Single-Lead (I)
"""

from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import time
import joblib
import numpy as np
import pandas as pd
from xgboost import XGBClassifier

from ami_detection.config import load_config
from ami_detection.data_loader import (
    PTBXL_LEAD_NAMES,
    get_patient_splits,
    load_ptbxl_metadata,
    load_wfdb_signal,
    map_diagnostic_labels,
)
from ami_detection.evaluate import compute_classification_metrics, evaluate_and_save_report
from ami_detection.median_beat import extract_median_beat_features
from ami_detection.preprocessing import preprocess_ecg
from ami_detection.utils import ensure_dir, set_seed


def _process_single_record(args):
    ecg_id, rel_path, dataset_dir = args
    full_path = dataset_dir / rel_path
    raw_sig = load_wfdb_signal(full_path)
    # Zero-phase bandpass 0.5-40 Hz at 500 Hz, keep mV amplitude (normalize=False) for true J-point/ST amplitudes!
    proc_sig, _ = preprocess_ecg(
        raw_sig,
        fs=500.0,
        expected_channels=12,
        target_samples=5000,
        apply_bandpass=True,
        lowcut=0.5,
        highcut=40.0,
        normalize=False,
    )
    feats = extract_median_beat_features(proc_sig, fs=500.0, lead_names=PTBXL_LEAD_NAMES)
    return ecg_id, feats


def extract_or_load_500hz_features(labeled_df: pd.DataFrame, data_dir: Path, cache_path: Path):
    if cache_path.exists():
        print(f"[+] Loading cached 500 Hz Median Beat features from {cache_path} ...")
        data = np.load(cache_path, allow_pickle=True)
        X = data["X"]
        y = data["y"]
        ecg_ids = data["ecg_ids"]
        folds = data["folds"]
        feature_names = data["feature_names"].tolist()
        return X, y, ecg_ids, folds, feature_names

    print(f"[*] Extracting 500 Hz Median Beat & J-point features for {len(labeled_df)} records (8 threads)...")
    t0 = time.time()
    tasks = [(int(idx), row["filename_hr"], data_dir) for idx, row in labeled_df.iterrows()]

    results = {}
    with ThreadPoolExecutor(max_workers=8) as ex:
        for i, (ecg_id, feats) in enumerate(ex.map(_process_single_record, tasks), start=1):
            results[ecg_id] = feats
            if i % 2000 == 0 or i == len(tasks):
                print(f"    Processed {i}/{len(tasks)} records ({time.time() - t0:.1f}s)")

    ordered_ids = [int(idx) for idx in labeled_df.index]
    feat_df = pd.DataFrame([results[eid] for eid in ordered_ids])
    feature_names = feat_df.columns.tolist()
    X = feat_df.values.astype(np.float32)
    y = labeled_df["target"].values.astype(np.int32)
    ecg_ids = np.array(ordered_ids, dtype=np.int32)
    folds = labeled_df["strat_fold"].values.astype(np.int32)

    ensure_dir(cache_path.parent)
    np.savez_compressed(
        cache_path,
        X=X,
        y=y,
        ecg_ids=ecg_ids,
        folds=folds,
        feature_names=np.array(feature_names, dtype=object),
    )
    print(f"[+] Cached 500 Hz features ({X.shape}) to {cache_path}")
    return X, y, ecg_ids, folds, feature_names


def train_and_eval_gbdt(
    X_train, y_train, X_val, y_val, X_test, y_test,
    feature_names: list[str],
    lead_filter: list[str] | None,
    experiment_name: str,
):
    if lead_filter is not None:
        prefixes = tuple(f"{l}_" for l in lead_filter)
        keep_idx = [
            i for i, name in enumerate(feature_names)
            if name.startswith("global_") or name.startswith(prefixes)
        ]
    else:
        keep_idx = list(range(len(feature_names)))

    sel_names = [feature_names[i] for i in keep_idx]
    X_tr, X_va, X_te = X_train[:, keep_idx], X_val[:, keep_idx], X_test[:, keep_idx]

    n_neg = int(np.sum(y_train == 0))
    n_pos = int(np.sum(y_train == 1))
    scale_pos = n_neg / max(n_pos, 1)

    clf = XGBClassifier(
        n_estimators=500,
        max_depth=5,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        scale_pos_weight=scale_pos,
        eval_metric="logloss",
        early_stopping_rounds=30,
        random_state=42,
        n_jobs=-1,
    )
    clf.fit(X_tr, y_train, eval_set=[(X_va, y_val)], verbose=False)

    y_prob = clf.predict_proba(X_te)[:, 1]
    metrics_05 = evaluate_and_save_report(
        y_true=y_test,
        y_prob=y_prob,
        experiment_name=experiment_name,
        metrics_dir="reports/metrics",
        figures_dir="reports/figures",
        threshold=0.50,
    )
    metrics_03 = compute_classification_metrics(y_test, y_prob, threshold=0.30)

    model_path = ensure_dir("models") / f"{experiment_name}.joblib"
    joblib.dump({"model": clf, "feature_names": sel_names, "keep_idx": keep_idx}, model_path)

    # Top 8 clinical features
    importances = clf.feature_importances_
    top_idx = np.argsort(importances)[::-1][:8]
    top_feats = [(sel_names[i], float(importances[i])) for i in top_idx]

    return metrics_05, metrics_03, top_feats, y_prob


def main():
    set_seed(42)
    config = load_config("configs/default.yaml")
    data_dir = Path(config.dataset.raw_dir)

    print("=" * 75)
    print("  PHASE 6: 500 Hz MEDIAN BEAT + J-POINT/ST FEATURES & XGBOOST (GBDT)")
    print("=" * 75)

    metadata_df, scp_df = load_ptbxl_metadata(data_dir, sampling_rate=500)
    labeled_df = map_diagnostic_labels(
        metadata_df, scp_df, task=config.labeling.task, min_confidence=config.labeling.min_confidence
    )

    cache_path = Path("data/processed/ptbxl_500hz_median_features.npz")
    X, y, ecg_ids, folds, feature_names = extract_or_load_500hz_features(labeled_df, data_dir, cache_path)

    train_mask = np.isin(folds, config.labeling.train_folds)
    val_mask = np.isin(folds, config.labeling.val_folds)
    test_mask = np.isin(folds, config.labeling.test_folds)

    X_train, y_train = X[train_mask], y[train_mask]
    X_val, y_val = X[val_mask], y[val_mask]
    X_test, y_test = X[test_mask], y[test_mask]

    print(f"\nSplits -> Train: {len(y_train)}, Val: {len(y_val)}, Test: {len(y_test)} | Features: {X.shape[1]}")

    configs = [
        ("12-Lead GBDT (500Hz)", None, "gbdt_500hz_12lead"),
        ("Wearable 3-Lead GBDT (I, II, V2)", ["I", "II", "V2"], "gbdt_500hz_3lead"),
        ("Smartwatch Lead I GBDT (500Hz)", ["I"], "gbdt_500hz_lead1"),
    ]

    print("\n" + "=" * 88)
    print(f"{'Model Configuration':<34} | {'AUROC':<7} | {'Sens (0.50)':<11} | {'Spec (0.50)':<11} | {'Sens (0.30)':<11}")
    print("-" * 88)

    summary = {}
    for label, leads, exp_name in configs:
        m05, m03, top_feats, _ = train_and_eval_gbdt(
            X_train, y_train, X_val, y_val, X_test, y_test,
            feature_names, leads, exp_name,
        )
        print(
            f"{label:<34} | {m05['auroc']:<7.4f} | {m05['sensitivity']*100:<10.1f}% | "
            f"{m05['specificity']*100:<10.1f}% | {m03['sensitivity']*100:<10.1f}%"
        )
        summary[exp_name] = {
            "metrics_050": m05,
            "metrics_030": m03,
            "top_features": top_feats,
        }

    print("=" * 88)
    print("\nTop 8 Clinical Features (12-Lead 500Hz GBDT):")
    for fname, imp in summary["gbdt_500hz_12lead"]["top_features"]:
        print(f"  - {fname:<18}: {imp:.4f}")

    with open("reports/metrics/phase6_gbdt_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print("\n[+] Phase 6 summary saved to reports/metrics/phase6_gbdt_summary.json")


if __name__ == "__main__":
    main()

