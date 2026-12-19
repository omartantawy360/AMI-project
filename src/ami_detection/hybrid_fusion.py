"""Phase 6.5: Hybrid Fusion Model combining 1D-CNN Deep Embeddings with 500 Hz J-Point/ST Features."""

from typing import List, Optional, Tuple
import numpy as np
import torch
import torch.nn as nn
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from ami_detection.train_cnn import ECG1DCNN


def extract_cnn_embeddings_and_probs(
    model: ECG1DCNN,
    dataloader: torch.utils.data.DataLoader,
    device: torch.device,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Extract 256-dim penultimate global-pooled embeddings, probabilities, labels, and ecg_ids."""
    model.eval()
    all_emb = []
    all_prob = []
    all_y = []
    all_ids = []

    with torch.no_grad():
        for signals, targets, info in dataloader:
            signals = signals.to(device)
            feat = model.stage1(signals)
            feat = model.stage2(feat)
            feat = model.stage3(feat)
            feat = model.stage4(feat)
            pooled = model.global_pool(feat).squeeze(-1)  # (B, 256)
            logits = model.classifier(pooled)             # (B, 1)
            probs = torch.sigmoid(logits).squeeze(-1)

            all_emb.append(pooled.cpu().numpy())
            all_prob.append(probs.cpu().numpy())
            all_y.append(targets.squeeze(-1).cpu().numpy())
            all_ids.append(info["ecg_id"].numpy())

    return (
        np.concatenate(all_emb, axis=0),
        np.concatenate(all_prob, axis=0),
        np.concatenate(all_y, axis=0).astype(np.int32),
        np.concatenate(all_ids, axis=0).astype(np.int32),
    )


class HybridFusionClassifier:
    """Meta-classifier fusing 1D-CNN deep embeddings + 500 Hz Median Beat J-point/ST features."""

    def __init__(self, c_reg: float = 0.1, random_state: int = 42):
        self.pipeline = Pipeline([
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(
                C=c_reg,
                max_iter=1000,
                class_weight="balanced",
                random_state=random_state,
            )),
        ])

    @staticmethod
    def build_fusion_matrix(
        cnn_emb: np.ndarray,
        cnn_prob: np.ndarray,
        gbdt_features: np.ndarray,
        gbdt_prob: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        parts = [cnn_emb, cnn_prob.reshape(-1, 1), gbdt_features]
        if gbdt_prob is not None:
            parts.append(gbdt_prob.reshape(-1, 1))
        return np.hstack(parts).astype(np.float32)

    def fit(self, X_fused: np.ndarray, y: np.ndarray) -> "HybridFusionClassifier":
        self.pipeline.fit(X_fused, y)
        return self

    def predict_proba(self, X_fused: np.ndarray) -> np.ndarray:
        return self.pipeline.predict_proba(X_fused)[:, 1]

