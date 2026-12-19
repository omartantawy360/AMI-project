"""External Dataset Validation & Cross-Cohort Adaptation on PhysioNet PTB Diagnostic (ptbdb).

Part A: Zero-retraining external validation of all PTB-XL models on unseen `ptbdb`
        cohort (1000 Hz -> 500 Hz / 100 Hz, 12-lead + 3-lead ['I', 'II', 'V2']).
Part B: Strict patient-split (70% train / 30% held-out test) joint training combining
        PTB-XL (Folds 1-8) + ptbdb-train, tuned on PTB-XL Fold 9, and evaluated on
        both ptbdb-test (unseen external patients) and PTB-XL Fold 10.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Tuple
import joblib
import numpy as np
import pandas as pd
import torch
import wfdb
from scipy.signal import resample_poly
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from ami_detection.config import load_config
from ami_detection.data_loader import (
    PTBXL_LEAD_NAMES,
    get_patient_splits,
    load_ptbxl_metadata,
    map_diagnostic_labels,
)
from ami_detection.evaluate import compute_classification_metrics
from ami_detection.median_beat import extract_median_beat_features
from ami_detection.preprocessing import preprocess_ecg
from ami_detection.sqi import sigmoid_np
from ami_detection.utils import ensure_dir, save_json, set_seed

from scripts.build_peak_ensemble import (
    extract_100hz_binary,
    extract_100hz_multilabel,
    extract_500hz_resnet,
    find_threshold_for_specificity,
    find_youden_threshold,
    preload_f16,
)


STD_12_LOWER = [l.lower() for l in PTBXL_LEAD_NAMES]


def load_ptbdb_processed(manifest_csv: Path, base_dir: Path) -> Dict[str, object]:
    """Load ptbdb records, resample 1000Hz -> 500Hz & 100Hz, and extract Median Beat features."""
    df = pd.read_csv(manifest_csv)
    cache = np.load("data/processed/ptbxl_500hz_median_features.npz", allow_pickle=True)
    feat_names: List[str] = cache["feature_names"].tolist()
    gbdt_bundle = joblib.load("models/gbdt_500hz_3lead.joblib")
    gbdt_clf = gbdt_bundle["model"]
    keep_idx = gbdt_bundle["keep_idx"]

    X_500_3_list, X_100_3_list, X_mb_list = [], [], []
    labels, groups, patients, reasons = [], [], [], []
    skipped = 0

    for _, row in df.iterrows():
        rec_path = base_dir / row["record"]
        if not (rec_path.with_suffix(".dat")).exists():
            skipped += 1
            continue
        try:
            sig, fields = wfdb.rdsamp(str(rec_path), channels=list(range(12)))  # (samples, 12 ECG leads) @ 1000 Hz
        except Exception:
            skipped += 1
            continue

        sig_names = [s.lower() for s in fields["sig_name"]]
        if not all(l in sig_names for l in STD_12_LOWER):
            skipped += 1
            continue

        lead_idx = [sig_names.index(l) for l in STD_12_LOWER]
        sig_12_1000 = sig[:, lead_idx].T.astype(np.float64)  # (12, L)

        # Resample 1000 Hz -> 500 Hz
        sig_12_500 = resample_poly(sig_12_1000, up=1, down=2, axis=-1)
        # Skip first 1.0s (500 samples) if long enough to avoid amplifier settling
        if sig_12_500.shape[1] >= 6000:
            sig_12_500 = sig_12_500[:, 500:5500]

        # 500 Hz unnormalized for Median Beat J-point/ST features
        proc_500_unnorm, _ = preprocess_ecg(
            sig_12_500, fs=500.0, expected_channels=12, target_samples=5000,
            apply_bandpass=True, lowcut=0.5, highcut=40.0, normalize=False,
        )
        feats_dict = extract_median_beat_features(proc_500_unnorm, fs=500.0, lead_names=PTBXL_LEAD_NAMES)
        feat_vec = np.array([feats_dict[k] for k in feat_names], dtype=np.float32)[keep_idx]

        # 500 Hz normalized 3-lead ['I', 'II', 'V2'] -> indices [0, 1, 7]
        proc_500_norm, _ = preprocess_ecg(
            sig_12_500, fs=500.0, expected_channels=12, target_samples=5000,
            apply_bandpass=True, lowcut=0.5, highcut=40.0, normalize=True,
        )
        # 100 Hz normalized 3-lead
        sig_12_100 = resample_poly(sig_12_500, up=1, down=5, axis=-1)
        proc_100_norm, _ = preprocess_ecg(
            sig_12_100, fs=100.0, expected_channels=12, target_samples=1000,
            apply_bandpass=True, lowcut=0.5, highcut=40.0, normalize=True,
        )

        X_500_3_list.append(proc_500_norm[[0, 1, 7], :].astype(np.float16))
        X_100_3_list.append(proc_100_norm[[0, 1, 7], :].astype(np.float16))
        X_mb_list.append(feat_vec)
        labels.append(int(row["label_binary"]))
        groups.append(str(row["group"]))
        patients.append(str(row["patient_id"]))
        reasons.append(str(row["reason"]))

    X_mb = np.vstack(X_mb_list).astype(np.float32)
    p_gbdt = gbdt_clf.predict_proba(X_mb)[:, 1].reshape(-1, 1).astype(np.float32)

    return {
        "X_500_3": torch.from_numpy(np.stack(X_500_3_list, axis=0)),
        "X_100_3": torch.from_numpy(np.stack(X_100_3_list, axis=0)),
        "X_mb": X_mb,
        "p_gbdt": p_gbdt,
        "y": np.array(labels, dtype=np.int32),
        "groups": np.array(groups),
        "patients": np.array(patients),
        "reasons": np.array(reasons),
        "skipped": skipped,
    }


def eval_threshold_pair(y_true: np.ndarray, probs: np.ndarray, t_high: float = 0.50, t_low: float = 0.325) -> Dict[str, object]:
    m_hi = compute_classification_metrics(y_true, probs, threshold=t_high)
    m_lo = compute_classification_metrics(y_true, probs, threshold=t_low)
    return {
        "auroc": round(m_hi["auroc"], 4),
        "pr_auc": round(m_hi["pr_auc"], 4),
        f"at_{t_high}": {
            "accuracy": round(m_hi["accuracy"], 4),
            "sensitivity": round(m_hi["sensitivity"], 4),
            "specificity": round(m_hi["specificity"], 4),
        },
        f"at_{t_low}": {
            "accuracy": round(m_lo["accuracy"], 4),
            "sensitivity": round(m_lo["sensitivity"], 4),
            "specificity": round(m_lo["specificity"], 4),
        },
    }


def main():
    set_seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Running External PTB Diagnostic Validation on {device}...", flush=True)

    ptb_dir = Path("data/external/ptbdb")
    ext = load_ptbdb_processed(ptb_dir / "manifest.csv", ptb_dir)
    n_tot = len(ext["y"])
    mi_norm_mask = np.isin(ext["groups"], ["MI", "NORM"])
    print(
        f"Loaded external ptbdb: {n_tot} records (skipped {ext['skipped']}) | "
        f"MI={int((ext['groups']=='MI').sum())}, NORM={int((ext['groups']=='NORM').sum())}, "
        f"OTHER_CARDIAC={int((ext['groups']=='OTHER_CARDIAC').sum())}",
        flush=True,
    )

    # Extract deep representations from our 4 PTB-XL neural models (ZERO retraining!)
    e500, l500 = extract_500hz_resnet(ext["X_500_3"], "models/wearable_3lead_500hz_resnet_best.pt", device)
    eml, lml = extract_100hz_multilabel(ext["X_100_3"], "models/wearable_3lead_multilabel_best.pt", device)
    ehn, lhn = extract_100hz_binary(ext["X_100_3"], "models/wearable_3lead_hardneg_best.pt", device)
    eor, lor = extract_100hz_binary(ext["X_100_3"], "models/wearable_reduced_3lead_best.pt", device)

    L_u_ext = np.hstack([l500, lml, lhn, lor]).astype(np.float32)
    X_u_ext = np.hstack([e500, eml, ehn, eor, L_u_ext]).astype(np.float32)
    L_m_ext = np.hstack([L_u_ext, ext["p_gbdt"], ext["X_mb"][:, :30]]).astype(np.float32)
    X_m_ext = np.hstack([X_u_ext, ext["X_mb"], ext["p_gbdt"]]).astype(np.float32)

    ens_u = joblib.load("models/peak_universal_3lead_ensemble.joblib")
    ens_m = joblib.load("models/peak_500hz_mega_hybrid.joblib")

    probs_map = {
        "resnet_500hz_5class": sigmoid_np(l500[:, 0]),
        "cnn_100hz_5class": sigmoid_np(lml[:, 0]),
        "cnn_100hz_hardneg": sigmoid_np(lhn[:, 0]),
        "cnn_100hz_orig": sigmoid_np(lor[:, 0]),
        "universal_ensemble": ens_u["w"] * ens_u["lr"].predict_proba(X_u_ext)[:, 1] + (1 - ens_u["w"]) * ens_u["hgb"].predict_proba(L_u_ext)[:, 1],
        "mega_hybrid_500hz": ens_m["w"] * ens_m["lr"].predict_proba(X_m_ext)[:, 1] + (1 - ens_m["w"]) * ens_m["hgb"].predict_proba(L_m_ext)[:, 1],
    }

    zero_shot = {"mi_vs_healthy": {}, "mi_vs_all_external": {}}
    y_all = ext["y"]
    y_mn = ext["y"][mi_norm_mask]
    other_mask = ext["groups"] == "OTHER_CARDIAC"

    print("\n=== PART A: ZERO-RETRAINING EXTERNAL VALIDATION ON PTBDB ===", flush=True)
    for mname, probs in probs_map.items():
        r_mn = eval_threshold_pair(y_mn, probs[mi_norm_mask], 0.50, 0.30)
        r_all = eval_threshold_pair(y_all, probs, 0.50, 0.30)
        r_all["other_cardiac_fpr_at_0_50"] = round(float(np.mean(probs[other_mask] >= 0.50)), 4)
        zero_shot["mi_vs_healthy"][mname] = r_mn
        zero_shot["mi_vs_all_external"][mname] = r_all
        print(
            f"  [{mname:22s}] MI vs Healthy AUROC={r_mn['auroc']:.4f} (@0.30 Sens={r_mn['at_0.3']['sensitivity']:.3f} Spec={r_mn['at_0.3']['specificity']:.3f}) | "
            f"MI vs All AUROC={r_all['auroc']:.4f} (OtherCard FPR@0.5={r_all['other_cardiac_fpr_at_0_50']:.3f})",
            flush=True,
        )

    # === PART B: CROSS-COHORT ADAPTATION (PTB-XL Train + 70% ptbdb Train -> Unseen 30% ptbdb Test + PTB-XL Fold 10) ===
    print("\n=== PART B: CROSS-COHORT ADAPTATION (PTB-XL + 70% ptbdb-train) ===", flush=True)
    unique_pats = np.unique(ext["patients"])
    rng = np.random.default_rng(42)
    rng.shuffle(unique_pats)
    split_idx = int(0.70 * len(unique_pats))
    train_pats = set(unique_pats[:split_idx])
    ext_tr_mask = np.array([p in train_pats for p in ext["patients"]], dtype=bool)
    ext_te_mask = ~ext_tr_mask

    # Load PTB-XL splits and extract same Universal/Mega features for joint training
    config = load_config("configs/default.yaml")
    data_dir = Path(config.dataset.raw_dir)
    meta_500, scp_df = load_ptbxl_metadata(data_dir, sampling_rate=500)
    df_all = map_diagnostic_labels(meta_500, scp_df, task="mi_vs_all", min_confidence=config.labeling.min_confidence)
    tr_all, va_all, te_all = get_patient_splits(df_all)
    df_norm = map_diagnostic_labels(meta_500, scp_df, task="ami_vs_norm", min_confidence=config.labeling.min_confidence)
    _, _, te_norm = get_patient_splits(df_norm)

    cache = np.load("data/processed/ptbxl_500hz_median_features.npz", allow_pickle=True)
    cache_X, cache_ids = cache["X"], cache["ecg_ids"]
    id_to_row = {int(eid): idx for idx, eid in enumerate(cache_ids)}
    gbdt_bundle = joblib.load("models/gbdt_500hz_3lead.joblib")
    gbdt_clf, keep_idx = gbdt_bundle["model"], gbdt_bundle["keep_idx"]

    def get_ptbxl_mats(df_sub, label):
        X500, y500, ids = preload_f16(df_sub, data_dir, 500, label)
        X100, _, _ = preload_f16(df_sub, data_dir, 100, label)
        fe500, fl500 = extract_500hz_resnet(X500, "models/wearable_3lead_500hz_resnet_best.pt", device)
        feml, flml = extract_100hz_multilabel(X100, "models/wearable_3lead_multilabel_best.pt", device)
        fehn, flhn = extract_100hz_binary(X100, "models/wearable_3lead_hardneg_best.pt", device)
        feor, flor = extract_100hz_binary(X100, "models/wearable_reduced_3lead_best.pt", device)
        L_u = np.hstack([fl500, flml, flhn, flor]).astype(np.float32)
        X_u = np.hstack([fe500, feml, fehn, feor, L_u]).astype(np.float32)
        return X_u, L_u, y500, ids

    Xu_tr, Lu_tr, y_tr_ptbxl, ids_tr = get_ptbxl_mats(tr_all, "Tr")
    Xu_va, Lu_va, y_va_ptbxl, ids_va = get_ptbxl_mats(va_all, "Va")
    Xu_te, Lu_te, y_te_ptbxl, ids_te = get_ptbxl_mats(te_all, "TeAll")
    Xu_ten, Lu_ten, y_ten_ptbxl, ids_ten = get_ptbxl_mats(te_norm, "TeNorm")

    # Joint Universal Ensemble (upweight ptbdb-train samples 5x so domain shift is learned)
    Xu_joint_tr = np.vstack([Xu_tr] + [X_u_ext[ext_tr_mask]] * 5)
    Lu_joint_tr = np.vstack([Lu_tr] + [L_u_ext[ext_tr_mask]] * 5)
    y_joint_tr = np.concatenate([y_tr_ptbxl] + [ext["y"][ext_tr_mask]] * 5)

    lr_joint = Pipeline([
        ("scaler", StandardScaler()),
        ("clf", LogisticRegression(C=0.01, max_iter=1500, class_weight="balanced", random_state=42)),
    ]).fit(Xu_joint_tr, y_joint_tr)
    hgb_joint = HistGradientBoostingClassifier(
        max_iter=200, max_depth=4, learning_rate=0.05, min_samples_leaf=40, l2_regularization=2.0, random_state=42
    ).fit(Lu_joint_tr, y_joint_tr)

    def pred_joint_u(Xf, Lf):
        return 0.85 * lr_joint.predict_proba(Xf)[:, 1] + 0.15 * hgb_joint.predict_proba(Lf)[:, 1]

    p_ext_te_before = probs_map["universal_ensemble"][ext_te_mask]
    p_ext_te_after = pred_joint_u(X_u_ext[ext_te_mask], L_u_ext[ext_te_mask])
    p_ptbxl_f10_after = pred_joint_u(Xu_te, Lu_te)
    p_ptbxl_norm_after = pred_joint_u(Xu_ten, Lu_ten)

    y_ext_te = ext["y"][ext_te_mask]
    ext_te_mn_mask = np.isin(ext["groups"][ext_te_mask], ["MI", "NORM"])

    # Joint Mega-Hybrid (500Hz Median Beat + ResNet + CNNs)
    def align_mb(Xu, Lu, ys, ids):
        mask = np.array([int(e) in id_to_row for e in ids], dtype=bool)
        rows = [id_to_row[int(e)] for e in ids[mask]]
        X5 = cache_X[rows][:, keep_idx].astype(np.float32)
        pg = gbdt_clf.predict_proba(X5)[:, 1].reshape(-1, 1).astype(np.float32)
        return np.hstack([Xu[mask], X5, pg]).astype(np.float32), np.hstack([Lu[mask], pg, X5[:, :30]]).astype(np.float32), ys[mask]

    Xm_tr, Lm_tr, ym_tr = align_mb(Xu_tr, Lu_tr, y_tr_ptbxl, ids_tr)
    Xm_va, Lm_va, ym_va = align_mb(Xu_va, Lu_va, y_va_ptbxl, ids_va)
    Xm_te, Lm_te, ym_te = align_mb(Xu_ten, Lu_ten, y_ten_ptbxl, ids_ten)

    Xm_joint = np.vstack([Xm_tr] + [X_m_ext[ext_tr_mask]] * 5)
    Lm_joint = np.vstack([Lm_tr] + [L_m_ext[ext_tr_mask]] * 5)
    ym_joint = np.concatenate([ym_tr] + [ext["y"][ext_tr_mask]] * 5)

    lr_mj = Pipeline([
        ("scaler", StandardScaler()),
        ("clf", LogisticRegression(C=0.01, max_iter=1500, class_weight="balanced", random_state=42)),
    ]).fit(Xm_joint, ym_joint)
    hgb_mj = HistGradientBoostingClassifier(
        max_iter=200, max_depth=4, learning_rate=0.05, min_samples_leaf=40, l2_regularization=2.0, random_state=42
    ).fit(Lm_joint, ym_joint)

    def pred_joint_m(Xf, Lf):
        return 0.90 * lr_mj.predict_proba(Xf)[:, 1] + 0.10 * hgb_mj.predict_proba(Lf)[:, 1]

    p_m_ext_before = probs_map["mega_hybrid_500hz"][ext_te_mask]
    p_m_ext_after = pred_joint_m(X_m_ext[ext_te_mask], L_m_ext[ext_te_mask])
    p_m_ptbxl_after = pred_joint_m(Xm_te, Lm_te)
    t_spec96 = find_threshold_for_specificity(ym_va, pred_joint_m(Xm_va, Lm_va), 0.96)
    t_youden = find_youden_threshold(ym_va, pred_joint_m(Xm_va, Lm_va))

    joblib.dump({"lr": lr_mj, "hgb": hgb_mj, "t_spec96": t_spec96, "t_youden": t_youden}, "models/cross_cohort_mega_hybrid.joblib")

    report = {
        "external_cohort_summary": {
            "total_records": int(n_tot),
            "skipped": ext["skipped"],
            "mi_count": int((ext["groups"] == "MI").sum()),
            "healthy_count": int((ext["groups"] == "NORM").sum()),
            "other_cardiac_count": int((ext["groups"] == "OTHER_CARDIAC").sum()),
        },
        "part_a_zero_retraining": zero_shot,
        "part_b_cross_cohort_adaptation": {
            "ptbdb_heldout_test_count": int(len(y_ext_te)),
            "ptbdb_heldout_mi_vs_healthy_count": int(ext_te_mn_mask.sum()),
            "universal_ptbdb_test_before": eval_threshold_pair(y_ext_te, p_ext_te_before, 0.50, 0.30),
            "universal_ptbdb_test_after": eval_threshold_pair(y_ext_te, p_ext_te_after, 0.50, 0.30),
            "universal_ptbxl_fold10_after": eval_threshold_pair(y_te_ptbxl, p_ptbxl_f10_after, 0.50, 0.30),
            "mega_hybrid_ptbdb_test_mn_before": eval_threshold_pair(y_ext_te[ext_te_mn_mask], p_m_ext_before[ext_te_mn_mask], 0.50, 0.35),
            "mega_hybrid_ptbdb_test_mn_after": eval_threshold_pair(y_ext_te[ext_te_mn_mask], p_m_ext_after[ext_te_mn_mask], 0.50, 0.35),
            "mega_hybrid_ptbxl_fold10_after_spec96": compute_classification_metrics(ym_te, p_m_ptbxl_after, threshold=t_spec96),
            "mega_hybrid_ptbxl_fold10_after_youden": compute_classification_metrics(ym_te, p_m_ptbxl_after, threshold=t_youden),
        },
    }

    ensure_dir("reports/metrics")
    save_json(report, Path("reports/metrics/external_ptbdb_validation.json"))
    print("\n[+] Saved external validation & adaptation results to reports/metrics/external_ptbdb_validation.json", flush=True)


if __name__ == "__main__":
    main()
