"""1D Convolutional Neural Network (PyTorch) for multichannel ECG classification."""

from dataclasses import asdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import ReduceLROnPlateau

from ami_detection.config import AppConfig, load_config
from ami_detection.data_loader import (
    get_patient_splits,
    load_ptbxl_metadata,
    map_diagnostic_labels,
)
from ami_detection.dataset import build_dataloaders
from ami_detection.evaluate import compute_classification_metrics, evaluate_and_save_report
from ami_detection.utils import ensure_dir, save_json, set_seed
from ami_detection.visualization import plot_training_history


class ConvBlock1D(nn.Module):
    """Convolutional block with BatchNorm, ReLU activation, MaxPooling, and Dropout."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int = 7,
        pool_size: int = 2,
        dropout: float = 0.2,
    ):
        super().__init__()
        padding = kernel_size // 2
        self.conv1 = nn.Conv1d(in_channels, out_channels, kernel_size, padding=padding, bias=False)
        self.bn1 = nn.BatchNorm1d(out_channels)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv1d(out_channels, out_channels, kernel_size=5, padding=2, bias=False)
        self.bn2 = nn.BatchNorm1d(out_channels)
        self.pool = nn.MaxPool1d(pool_size)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.relu(self.bn2(self.conv2(out)))
        out = self.pool(out)
        out = self.drop(out)
        return out


class ECG1DCNN(nn.Module):
    """1D CNN architecture for multichannel ECG binary classification.

    Accepts input tensors of shape (batch_size, in_channels, seq_len).
    Outputs raw scalar logit per sample.
    """

    def __init__(
        self,
        in_channels: int = 12,
        seq_len: int = 1000,
        base_channels: int = 32,
        dropout: float = 0.3,
    ):
        super().__init__()
        self.in_channels = in_channels
        self.seq_len = seq_len

        # Feature extractor stages
        self.stage1 = ConvBlock1D(in_channels, base_channels, kernel_size=7, pool_size=2, dropout=dropout * 0.5)
        self.stage2 = ConvBlock1D(base_channels, base_channels * 2, kernel_size=5, pool_size=2, dropout=dropout * 0.7)
        self.stage3 = ConvBlock1D(base_channels * 2, base_channels * 4, kernel_size=5, pool_size=2, dropout=dropout)
        self.stage4 = ConvBlock1D(base_channels * 4, base_channels * 8, kernel_size=3, pool_size=2, dropout=dropout)

        # Global pooling and dense classifier
        self.global_pool = nn.AdaptiveAvgPool1d(1)
        self.classifier = nn.Sequential(
            nn.Linear(base_channels * 8, 64),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(64, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x shape: (B, C, L)
        feat = self.stage1(x)
        feat = self.stage2(feat)
        feat = self.stage3(feat)
        feat = self.stage4(feat)

        pooled = self.global_pool(feat).squeeze(-1)  # (B, channels)
        logits = self.classifier(pooled)             # (B, 1)
        return logits


def train_one_epoch(
    model: nn.Module,
    dataloader: torch.utils.data.DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
) -> float:
    """Train for a single epoch and return mean loss."""
    model.train()
    running_loss = 0.0
    total_samples = 0

    for signals, targets, _ in dataloader:
        signals = signals.to(device)
        targets = targets.to(device)

        optimizer.zero_grad()
        logits = model(signals)
        loss = criterion(logits, targets)
        loss.backward()
        optimizer.step()

        running_loss += loss.item() * signals.size(0)
        total_samples += signals.size(0)

    return running_loss / max(total_samples, 1)


@torch.no_grad()
def evaluate_dataloader(
    model: nn.Module,
    dataloader: torch.utils.data.DataLoader,
    criterion: nn.Module,
    device: torch.device,
) -> Tuple[float, np.ndarray, np.ndarray]:
    """Evaluate model on a dataloader, returning loss, y_true, and predicted probabilities."""
    model.eval()
    running_loss = 0.0
    total_samples = 0
    all_targets = []
    all_probs = []

    for signals, targets, _ in dataloader:
        signals = signals.to(device)
        targets = targets.to(device)

        logits = model(signals)
        loss = criterion(logits, targets)
        probs = torch.sigmoid(logits)

        running_loss += loss.item() * signals.size(0)
        total_samples += signals.size(0)

        all_targets.append(targets.cpu().numpy())
        all_probs.append(probs.cpu().numpy())

    mean_loss = running_loss / max(total_samples, 1)
    y_true = np.concatenate(all_targets).flatten()
    y_prob = np.concatenate(all_probs).flatten()

    return mean_loss, y_true, y_prob


def train_cnn_model(
    config: Optional[AppConfig] = None,
    dataset_dir: Optional[Union[str, Path]] = None,
    metadata_df: Optional[pd.DataFrame] = None,
    scp_df: Optional[pd.DataFrame] = None,
    experiment_name: str = "cnn_1d",
) -> Dict[str, Any]:
    """Train and evaluate 1D CNN model for ECG classification."""
    if config is None:
        config = load_config()

    set_seed(config.project.random_seed)
    data_dir = Path(dataset_dir or config.dataset.raw_dir)
    device = torch.device(config.project.device)

    # 1. Load metadata if not supplied
    if metadata_df is None or scp_df is None:
        metadata_df, scp_df = load_ptbxl_metadata(
            data_dir, sampling_rate=config.dataset.sampling_rate
        )

    # 2. Map labels
    labeled_df = map_diagnostic_labels(
        metadata_df,
        scp_df,
        task=config.labeling.task,
        min_confidence=config.labeling.min_confidence,
    )

    # 3. Patient-level splits
    train_df, val_df, test_df = get_patient_splits(
        labeled_df,
        train_folds=config.labeling.train_folds,
        val_folds=config.labeling.val_folds,
        test_folds=config.labeling.test_folds,
    )

    # 4. DataLoaders
    train_loader, val_loader, test_loader = build_dataloaders(
        train_df=train_df,
        val_df=val_df,
        test_df=test_df,
        dataset_dir=data_dir,
        batch_size=config.cnn.batch_size,
        num_workers=0,  # safe default for Windows
        sampling_rate=config.dataset.sampling_rate,
        expected_channels=config.cnn.in_channels,
        target_samples=config.cnn.seq_len,
    )

    # 5. Initialize model, loss, optimizer
    model = ECG1DCNN(
        in_channels=config.cnn.in_channels,
        seq_len=config.cnn.seq_len,
        base_channels=config.cnn.base_channels,
        dropout=config.cnn.dropout,
    ).to(device)

    criterion = nn.BCEWithLogitsLoss()
    optimizer = AdamW(
        model.parameters(),
        lr=config.cnn.learning_rate,
        weight_decay=config.cnn.weight_decay,
    )
    scheduler = ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=2)

    models_dir = ensure_dir("models")
    checkpoint_path = models_dir / f"{experiment_name}_best.pt"

    best_val_loss = float("inf")
    patience_counter = 0
    history: Dict[str, List[float]] = {"train_loss": [], "val_loss": [], "val_auroc": []}

    print(f"Starting 1D CNN training on {device} (Max epochs: {config.cnn.max_epochs})...")

    for epoch in range(1, config.cnn.max_epochs + 1):
        train_loss = train_one_epoch(model, train_loader, criterion, optimizer, device)
        val_loss, val_true, val_prob = evaluate_dataloader(model, val_loader, criterion, device)
        scheduler.step(val_loss)

        val_metrics = compute_classification_metrics(val_true, val_prob)
        val_auroc = val_metrics["auroc"] if not np.isnan(val_metrics["auroc"]) else 0.0

        history["train_loss"].append(float(train_loss))
        history["val_loss"].append(float(val_loss))
        history["val_auroc"].append(float(val_auroc))

        print(
            f"Epoch {epoch:02d}/{config.cnn.max_epochs:02d} | "
            f"Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f} | "
            f"Val AUROC: {val_auroc:.4f}"
        )

        # Early stopping and checkpointing on validation loss
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            patience_counter = 0
            torch.save(
                {
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "val_loss": val_loss,
                    "val_metrics": val_metrics,
                    "config": asdict(config.cnn),
                },
                checkpoint_path,
            )
        else:
            patience_counter += 1
            if patience_counter >= config.cnn.early_stopping_patience:
                print(f"Early stopping triggered at epoch {epoch} (No improvement for {patience_counter} epochs).")
                break

    # Save training trajectory
    history_path = ensure_dir(config.evaluation.metrics_dir) / f"{experiment_name}_history.json"
    save_json(history, history_path)

    # Plot training trajectory
    trajectory_fig_path = ensure_dir(config.evaluation.figures_dir) / f"{experiment_name}_training_history.png"
    plot_training_history(history, trajectory_fig_path)

    # Load best checkpoint for final evaluation on test set
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    model.load_state_dict(checkpoint["model_state_dict"])
    print(f"Loaded best checkpoint from epoch {checkpoint['epoch']} with Val Loss: {checkpoint['val_loss']:.4f}")

    # Evaluate on held-out test set
    _, test_true, test_prob = evaluate_dataloader(model, test_loader, criterion, device)
    test_metrics = evaluate_and_save_report(
        y_true=test_true,
        y_prob=test_prob,
        experiment_name=experiment_name,
        metrics_dir=config.evaluation.metrics_dir,
        figures_dir=config.evaluation.figures_dir,
        threshold=config.cnn.decision_threshold,
    )

    return test_metrics
