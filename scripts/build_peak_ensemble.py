"""Peak Multi-Scale + 500 Hz Mega-Ensemble Builder & Evaluator.

Combines ALL complementary trained 3-Lead (I, II, V2) representations on GPU:
1. 500 Hz 1D-ResNet-SE (5-class): 192-dim embedding + 5 class logits
2. 100 Hz 1D-CNN Multi-Label (5-class): 256-dim embedding + 5 class logits
3. 100 Hz 1D-CNN Binary Hard-Neg: 256-dim embedding + binary logit
4. 100 Hz 1D-CNN Binary Original: 256-dim embedding + binary logit
5. 500 Hz Median Beat Clinical Features (149 J-point/ST features) + GBDT prob
   (for the cached ami_vs_norm cohort -> Peak Mega-Hybrid).

Trains meta-learners strictly on Folds 1-8, tunes blend & thresholds strictly
on Validation Fold 9, and evaluates once on Held-Out Fold 10.
"""

from __future__ import annotations

import gc
from pathlib import Path
from typing import Dict, List, Tuple
import joblib
import numpy as np
import torch
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from ami_detection.config import load_config
from ami_detection.data_loader import get_patient_splits, load_ptbxl_metadata, map_diagnostic_labels
from ami_detection.dataset import PTBXLECGDataset
from ami_detection.evaluate import compute_classification_metrics
from ami_detection.sqi import sigmoid_np
from ami_detection.train_cnn import ECG1DCNN
from ami_detection.utils import ensure_dir, save_json, set_seed

from scripts.run_pre_hardware_verification import build_confounder_datasets
from scripts.train_500hz_gpu import ECG500HzResNet
from scripts.train_multilabel_and_eval_all import ECG1DCNNMultiLabel


def preload_f16(df, data_dir: Path, sampling_rate: int, label: str) -> Tuple[torch.Tensor, np.ndarray, np.ndarray]:
    """Load ['I', 'II', 'V2'] signals into RAM as float16 with ecg_ids and targets."""
    target_samples = 5000 if sampling_rate == 500 else 1000
    ds = PTBXLECGDataset(
        df, data_dir, sampling_rate=sampling_rate, expected_channels=12,
        target_samples=target_samples, selected_leads=["I", "II", "V2"], cache_in_memory=False,
    )
    n = len(ds)
    X = np.empty((n, 3, target_samples), dtype=np.float16)
    y = np.empty(n, dtype=np.int32)
    ids = np.empty(n, dtype=np.int32)
    for i in range(n):
        sig, tgt, info = ds[i]
        X[i] = sig.numpy().astype(np.float16)
        y[i] = int(tgt.item())
        ids[i] = int(info["ecg_id"])
        if (i + 1) % 4000 == 0 or (i + 1) == n:
            print(f"  [{label}-{sampling_rate}Hz] Loaded {i + 1}/{n}", flush=True)
    return torch.from_numpy(X), y, ids


@torch.no_grad()
def extract_500hz_resnet(X_f16: torch.Tensor, ckpt_path: str, device: torch.device) -> Tuple[np.ndarray, np.ndarray]:
    model = ECG500HzResNet(in_channels=3, base_channels=32, dropout=0.25).to(device)
    model.load_state_dict(torch.load(ckpt_path, map_location=device, weights_only=False)["model_state_dict"])
    model.eval()
    embs, logits = [], []
    for s in range(0, len(X_f16), 128):
        bx = X_f16[s:s + 128].to(device=device, dtype=torch.float32)
        h = model.layer4(model.layer3(model.layer2(model.layer1(model.stem(bx)))))
        pooled = model.pool(h).squeeze(-1)
        out = model.head(pooled)
        embs.append(pooled.cpu().numpy())
        logits.append(out.cpu().numpy())
    return np.concatenate(embs, axis=0), np.concatenate(logits, axis=0)


@torch.no_grad()
def extract_100hz_multilabel(X_f16: torch.Tensor, ckpt_path: str, device: torch.device) -> Tuple[np.ndarray, np.ndarray]:
    model = ECG1DCNNMultiLabel(in_channels=3, seq_len=1000, base_channels=32, dropout=0.3).to(device)
    model.load_state_dict(torch.load(ckpt_path, map_location=device, weights_only=False)["model_state_dict"])
    model.eval()
    embs, logits = [], []
    for s in range(0, len(X_f16), 256):
        bx = X_f16[s:s + 256].to(device=device, dtype=torch.float32)
        f = model.stage4(model.stage3(model.stage2(model.stage1(bx))))
        pooled = model.global_pool(f).squeeze(-1)
        out = model.head(pooled)
        embs.append(pooled.cpu().numpy())
        logits.append(out.cpu().numpy())
    return np.concatenate(embs, axis=0), np.concatenate(logits, axis=0)


@torch.no_grad()
def extract_100hz_binary(X_f16: torch.Tensor, ckpt_path: str, device: torch.device) -> Tuple[np.ndarray, np.ndarray]:
    model = ECG1DCNN(in_channels=3, seq_len=1000, base_channels=32, dropout=0.3).to(device)
    model.load_state_dict(torch.load(ckpt_path, map_location=device, weights_only=False)["model_state_dict"])
    model.eval()
    embs, logits = [], []
    for s in range(0, len(X_f16), 256):
        bx = X_f16[s:s + 256].to(device=device, dtype=torch.float32)
        f = model.stage4(model.stage3(model.stage2(model.stage1(bx))))
        pooled = model.global_pool(f).squeeze(-1)
        out = model.classifier(pooled)
        embs.append(pooled.cpu().numpy())
        logits.append(out.cpu().numpy())
    return np.concatenate(embs, axis=0), np.concatenate(logits, axis=0)


def find_threshold_for_specificity(y_val: np.ndarray, p_val: np.ndarray, target_spec: float = 0.96) -> float:
    """Select lowest threshold on Validation Fold 9 achieving specificity >= target_spec."""
    neg_probs = np.sort(p_val[y_val == 0])
    idx = min(len(neg_probs) - 1, int(np.ceil(target_spec * len(neg_probs))))
    return float(neg_probs[idx])


def find_youden_threshold(y_val: np.ndarray, p_val: np.ndarray) -> float:
    best_t, best_j = 0.5, -1.0
    for t in np.linspace(0.15, 0.75, 121):
        m = compute_classification_metrics(y_val, p_val, threshold=float(t))
        j = m["sensitivity"] + m["specificity"] - 1.0
        if j > best_j:
            best_j, best_t = j, float(t)
    return best_t


def find_threshold_for_sensitivity(y_val: np.ndarray, p_val: np.ndarray, target_sens: float = 0.91) -> float:
    """Select highest threshold on Validation Fold 9 achieving sensitivity >= target_sens."""
    pos_probs = np.sort(p_val[y_val == 1])[::-1]
    idx = min(len(pos_probs) - 1, int(np.floor(target_sens * len(pos_probs))))
    return float(pos_probs[idx])


def fit_and_tune_stack(
    X_tr: np.ndarray, y_tr: np.ndarray,
    X_va: np.ndarray, y_va: np.ndarray,
    X_logits_tr: np.ndarray, X_logits_va: np.ndarray,
) -> Tuple[Pipeline, HistGradientBoostingClassifier, float, Dict[str, float]]:
    """Tune L2 LogisticRegression + HGB + blend weight strictly on Validation Fold 9."""
    best_c, best_lr_auc, best_lr = 0.01, -1.0, None
    for c_val in (0.002, 0.005, 0.01, 0.03, 0.1):
        pipe = Pipeline([
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(C=c_val, max_iter=1500, class_weight="balanced", random_state=42)),
        ])
        pipe.fit(X_tr, y_tr)
        pv = pipe.predict_proba(X_va)[:, 1]
        auc = compute_classification_metrics(y_va, pv, threshold=0.5)["auroc"]
        if auc > best_lr_auc:
            best_lr_auc, best_c, best_lr = auc, c_val, pipe

    hgb = HistGradientBoostingClassifier(
        max_iter=200, max_depth=4, learning_rate=0.05, min_samples_leaf=40,
        l2_regularization=2.0, random_state=42,
    )
    hgb.fit(X_logits_tr, y_tr)

    p_lr_va = best_lr.predict_proba(X_va)[:, 1]
    p_hg_va = hgb.predict_proba(X_logits_va)[:, 1]

    best_w, best_blend_auc = 1.0, -1.0
    for w in np.linspace(0.0, 1.0, 21):
        pb = w * p_lr_va + (1.0 - w) * p_hg_va
        auc = compute_classification_metrics(y_va, pb, threshold=0.5)["auroc"]
        if auc > best_blend_auc:
            best_blend_auc, best_w = auc, float(w)

    p_va_blend = best_w * p_lr_va + (1.0 - best_w) * p_hg_va
    thresholds = {
        "youden": round(find_youden_threshold(y_va, p_va_blend), 4),
        "spec_96": round(find_threshold_for_specificity(y_va, p_va_blend, 0.96), 4),
        "sens_91": round(find_threshold_for_sensitivity(y_va, p_va_blend, 0.91), 4),
        "val_auroc_lr": round(best_lr_auc, 4),
        "val_auroc_hgb": round(compute_classification_metrics(y_va, p_hg_va, threshold=0.5)["auroc"], 4),
        "val_auroc_blend": round(best_blend_auc, 4),
        "best_c": best_c,
        "blend_weight_lr": best_w,
    }
    return best_lr, hgb, best_w, thresholds


def main():
    set_seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}", flush=True)

    config = load_config("configs/default.yaml")
    data_dir = Path(config.dataset.raw_dir)
    meta_500, scp_df = load_ptbxl_metadata(data_dir, sampling_rate=500)
    df_all = map_diagnostic_labels(meta_500, scp_df, task="mi_vs_all", min_confidence=config.labeling.min_confidence)
    tr_all, va_all, te_all = get_patient_splits(df_all)

    df_norm = map_diagnostic_labels(meta_500, scp_df, task="ami_vs_norm", min_confidence=config.labeling.min_confidence)
    _, _, te_norm = get_patient_splits(df_norm)
    conf_dfs = build_confounder_datasets(meta_500, scp_df, min_confidence=config.labeling.min_confidence)

    # --- STEP 1: Extract 500 Hz ResNet-SE features then free 500 Hz RAM ---
    print("\n[1/4] Extracting 500 Hz ResNet-SE embeddings & logits...", flush=True)
    splits_500 = {
        "tr": preload_f16(tr_all, data_dir, 500, "Tr"),
        "va": preload_f16(va_all, data_dir, 500, "Va"),
        "te_all": preload_f16(te_all, data_dir, 500, "TeAll"),
        "te_norm": preload_f16(te_norm, data_dir, 500, "TeNorm"),
    }
    conf_500 = {c: preload_f16(cdf, data_dir, 500, f"Conf-{c}") for c, cdf in conf_dfs.items()}

    f500 = {k: extract_500hz_resnet(v[0], "models/wearable_3lead_500hz_resnet_best.pt", device) for k, v in splits_500.items()}
    f500_conf = {c: extract_500hz_resnet(v[0], "models/wearable_3lead_500hz_resnet_best.pt", device) for c, v in conf_500.items()}
    y_map = {k: v[1] for k, v in splits_500.items()}
    id_map = {k: v[2] for k, v in splits_500.items()}
    del splits_500, conf_500
    gc.collect()

    # --- STEP 2: Extract 100 Hz Multi-Model features then free 100 Hz RAM ---
    print("\n[2/4] Extracting 100 Hz (5-Class + HardNeg + Orig) embeddings & logits...", flush=True)
    splits_100 = {
        "tr": preload_f16(tr_all, data_dir, 100, "Tr"),
        "va": preload_f16(va_all, data_dir, 100, "Va"),
        "te_all": preload_f16(te_all, data_dir, 100, "TeAll"),
        "te_norm": preload_f16(te_norm, data_dir, 100, "TeNorm"),
    }
    conf_100 = {c: preload_f16(cdf, data_dir, 100, f"Conf-{c}") for c, cdf in conf_dfs.items()}

    f100_ml = {k: extract_100hz_multilabel(v[0], "models/wearable_3lead_multilabel_best.pt", device) for k, v in splits_100.items()}
    f100_hn = {k: extract_100hz_binary(v[0], "models/wearable_3lead_hardneg_best.pt", device) for k, v in splits_100.items()}
    f100_or = {k: extract_100hz_binary(v[0], "models/wearable_reduced_3lead_best.pt", device) for k, v in splits_100.items()}

    f100_ml_conf = {c: extract_100hz_multilabel(v[0], "models/wearable_3lead_multilabel_best.pt", device) for c, v in conf_100.items()}
    f100_hn_conf = {c: extract_100hz_binary(v[0], "models/wearable_3lead_hardneg_best.pt", device) for c, v in conf_100.items()}
    f100_or_conf = {c: extract_100hz_binary(v[0], "models/wearable_reduced_3lead_best.pt", device) for c, v in conf_100.items()}
    del splits_100, conf_100
    gc.collect()

    def build_universal_matrices(split_key: str, conf_key: str | None = None) -> Tuple[np.ndarray, np.ndarray]:
        if conf_key is None:
            e500, l500 = f500[split_key]
            eml, lml = f100_ml[split_key]
            ehn, lhn = f100_hn[split_key]
            eor, lor = f100_or[split_key]
        else:
            e500, l500 = f500_conf[conf_key]
            eml, lml = f100_ml_conf[conf_key]
            ehn, lhn = f100_hn_conf[conf_key]
            eor, lor = f100_or_conf[conf_key]
        logits_only = np.hstack([l500, lml, lhn, lor]).astype(np.float32)
        full = np.hstack([e500, eml, ehn, eor, logits_only]).astype(np.float32)
        return full, logits_only

    # --- STEP 3: Peak Universal 3-Lead Ensemble (Full mi_vs_all Cohort) ---
    print("\n[3/4] Tuning Peak Universal Ensemble on Fold 9 (mi_vs_all)...", flush=True)
    X_u_tr, L_u_tr = build_universal_matrices("tr")
    X_u_va, L_u_va = build_universal_matrices("va")
    X_u_te_all, L_u_te_all = build_universal_matrices("te_all")
    X_u_te_norm, L_u_te_norm = build_universal_matrices("te_norm")

    lr_u, hgb_u, w_u, th_u = fit_and_tune_stack(X_u_tr, y_map["tr"], X_u_va, y_map["va"], L_u_tr, L_u_va)

    def pred_u(X_full: np.ndarray, X_log: np.ndarray) -> np.ndarray:
        return w_u * lr_u.predict_proba(X_full)[:, 1] + (1.0 - w_u) * hgb_u.predict_proba(X_log)[:, 1]

    p_u_all = pred_u(X_u_te_all, L_u_te_all)
    p_u_norm = pred_u(X_u_te_norm, L_u_te_norm)
    conf_u_res = {}
    for cname in conf_dfs:
        Xc, Lc = build_universal_matrices("", conf_key=cname)
        pc = pred_u(Xc, Lc)
        conf_u_res[cname] = {
            "count": int(len(pc)),
            "fpr_at_0_50": round(float(np.mean(pc >= 0.50)), 4),
            "fpr_at_youden": round(float(np.mean(pc >= th_u["youden"])), 4),
            "fpr_at_spec96": round(float(np.mean(pc >= th_u["spec_96"])), 4),
        }

    # --- STEP 4: Peak 500 Hz Mega-Hybrid (+ 149 Median Beat features on ami_vs_norm) ---
    print("[4/4] Tuning Peak 500 Hz Mega-Hybrid on Fold 9 (ami_vs_norm + Median Beat)...", flush=True)
    cache = np.load("data/processed/ptbxl_500hz_median_features.npz", allow_pickle=True)
    cache_X = cache["X"]
    cache_ids = cache["ecg_ids"]
    id_to_row = {int(eid): idx for idx, eid in enumerate(cache_ids)}
    gbdt_bundle = joblib.load("models/gbdt_500hz_3lead.joblib")
    gbdt_clf = gbdt_bundle["model"]
    keep_idx = gbdt_bundle["keep_idx"]

    def align_mega(split_key: str) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        X_full, L_only = build_universal_matrices(split_key)
        ids = id_map[split_key]
        ys = y_map[split_key]
        mask = np.array([int(eid) in id_to_row for eid in ids], dtype=bool)
        rows = [id_to_row[int(eid)] for eid in ids[mask]]
        X_500 = cache_X[rows][:, keep_idx].astype(np.float32)
        p_gbdt = gbdt_clf.predict_proba(X_500)[:, 1].reshape(-1, 1).astype(np.float32)
        L_mega = np.hstack([L_only[mask], p_gbdt, X_500[:, :30]]).astype(np.float32)
        X_mega = np.hstack([X_full[mask], X_500, p_gbdt]).astype(np.float32)
        return X_mega, L_mega, ys[mask]

    Xm_tr, Lm_tr, ym_tr = align_mega("tr")
    Xm_va, Lm_va, ym_va = align_mega("va")
    Xm_te, Lm_te, ym_te = align_mega("te_norm")

    lr_m, hgb_m, w_m, th_m = fit_and_tune_stack(Xm_tr, ym_tr, Xm_va, ym_va, Lm_tr, Lm_va)
    p_m_te = w_m * lr_m.predict_proba(Xm_te)[:, 1] + (1.0 - w_m) * hgb_m.predict_proba(Lm_te)[:, 1]

    ensure_dir("models")
    joblib.dump({"lr": lr_u, "hgb": hgb_u, "w": w_u, "thresholds": th_u}, "models/peak_universal_3lead_ensemble.joblib")
    joblib.dump({"lr": lr_m, "hgb": hgb_m, "w": w_m, "thresholds": th_m}, "models/peak_500hz_mega_hybrid.joblib")

    report = {
        "universal_3lead_ensemble": {
            "fold9_tuning": th_u,
            "mi_vs_all_at_0_50": compute_classification_metrics(y_map["te_all"], p_u_all, threshold=0.50),
            "mi_vs_all_at_youden": compute_classification_metrics(y_map["te_all"], p_u_all, threshold=th_u["youden"]),
            "mi_vs_all_at_spec96": compute_classification_metrics(y_map["te_all"], p_u_all, threshold=th_u["spec_96"]),
            "mi_vs_all_at_sens91": compute_classification_metrics(y_map["te_all"], p_u_all, threshold=th_u["sens_91"]),
            "ami_vs_norm_at_0_50": compute_classification_metrics(y_map["te_norm"], p_u_norm, threshold=0.50),
            "ami_vs_norm_at_spec96": compute_classification_metrics(y_map["te_norm"], p_u_norm, threshold=th_u["spec_96"]),
            "ami_vs_norm_at_sens91": compute_classification_metrics(y_map["te_norm"], p_u_norm, threshold=th_u["sens_91"]),
            "confounders": conf_u_res,
        },
        "mega_hybrid_500hz_ami_vs_norm": {
            "test_count": int(len(ym_te)),
            "fold9_tuning": th_m,
            "at_0_50": compute_classification_metrics(ym_te, p_m_te, threshold=0.50),
            "at_youden": compute_classification_metrics(ym_te, p_m_te, threshold=th_m["youden"]),
            "at_spec96": compute_classification_metrics(ym_te, p_m_te, threshold=th_m["spec_96"]),
            "at_sens91": compute_classification_metrics(ym_te, p_m_te, threshold=th_m["sens_91"]),
        },
    }

    ensure_dir("reports/metrics")
    save_json(report, Path("reports/metrics/peak_ensemble_results.json"))

    print("\n" + "=" * 72, flush=True)
    print("  PEAK RESULTS ON HELD-OUT FOLD 10", flush=True)
    print("=" * 72, flush=True)
    u50 = report["universal_3lead_ensemble"]["mi_vs_all_at_0_50"]
    us96 = report["universal_3lead_ensemble"]["mi_vs_all_at_spec96"]
    un96 = report["universal_3lead_ensemble"]["ami_vs_norm_at_spec96"]
    m_spec = report["mega_hybrid_500hz_ami_vs_norm"]["at_spec96"]
    m_sens = report["mega_hybrid_500hz_ami_vs_norm"]["at_sens91"]
    m_you = report["mega_hybrid_500hz_ami_vs_norm"]["at_youden"]
    print(f"  Universal (mi_vs_all 2,050) AUROC={u50['auroc']:.4f} | @0.50 Sens={u50['sensitivity']:.3f} Spec={u50['specificity']:.3f} Acc={u50['accuracy']:.3f}", flush=True)
    print(f"  Universal (mi_vs_all) @Spec96 Sens={us96['sensitivity']:.3f} Spec={us96['specificity']:.3f}", flush=True)
    print(f"  Universal (ami_vs_norm) @Spec96 AUROC={un96['auroc']:.4f} Sens={un96['sensitivity']:.3f} Spec={un96['specificity']:.3f} Acc={un96['accuracy']:.3f}", flush=True)
    print(f"  Confounders FPR@0.50: { {k: v['fpr_at_0_50'] for k, v in conf_u_res.items()} }", flush=True)
    print(f"  Mega-Hybrid 500Hz (1,369) AUROC={m_you['auroc']:.4f} | @Youden Sens={m_you['sensitivity']:.3f} Spec={m_you['specificity']:.3f} Acc={m_you['accuracy']:.3f}", flush=True)
    print(f"  Mega-Hybrid 500Hz @Spec96 Sens={m_spec['sensitivity']:.3f} Spec={m_spec['specificity']:.3f} Acc={m_spec['accuracy']:.3f}", flush=True)
    print(f"  Mega-Hybrid 500Hz @Sens91 Sens={m_sens['sensitivity']:.3f} Spec={m_sens['specificity']:.3f} Acc={m_sens['accuracy']:.3f}", flush=True)


if __name__ == "__main__":
    main()
