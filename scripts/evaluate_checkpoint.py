"""Evaluate trained 1D-CNN model on the held-out test split."""

from pathlib import Path
import torch
import torch.nn as nn
from ami_detection.config import load_config
from ami_detection.data_loader import get_patient_splits, load_ptbxl_metadata, map_diagnostic_labels
from ami_detection.dataset import build_dataloaders
from ami_detection.evaluate import evaluate_and_save_report
from ami_detection.train_cnn import ECG1DCNN, evaluate_dataloader


def main():
    config = load_config("configs/default.yaml")
    data_dir = Path(config.dataset.raw_dir)
    device = torch.device("cpu")

    metadata_df, scp_df = load_ptbxl_metadata(data_dir, sampling_rate=config.dataset.sampling_rate)
    labeled_df = map_diagnostic_labels(metadata_df, scp_df, task=config.labeling.task, min_confidence=config.labeling.min_confidence)

    train_df, val_df, test_df = get_patient_splits(
        labeled_df,
        train_folds=config.labeling.train_folds,
        val_folds=config.labeling.val_folds,
        test_folds=config.labeling.test_folds,
    )

    _, _, test_loader = build_dataloaders(
        train_df=train_df,
        val_df=val_df,
        test_df=test_df,
        dataset_dir=data_dir,
        batch_size=config.cnn.batch_size,
        num_workers=0,
        sampling_rate=config.dataset.sampling_rate,
        expected_channels=config.cnn.in_channels,
        target_samples=config.cnn.seq_len,
    )

    model = ECG1DCNN(
        in_channels=config.cnn.in_channels,
        seq_len=config.cnn.seq_len,
        base_channels=config.cnn.base_channels,
        dropout=config.cnn.dropout,
    ).to(device)

    checkpoint_path = Path("models/cnn_1d_ptbxl_best.pt")
    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model_state_dict"])
    print(f"Loaded checkpoint from epoch {ckpt['epoch']} (Val Loss: {ckpt['val_loss']:.4f})")

    criterion = nn.BCEWithLogitsLoss()
    _, test_true, test_prob = evaluate_dataloader(model, test_loader, criterion, device)

    results = evaluate_and_save_report(
        y_true=test_true,
        y_prob=test_prob,
        experiment_name="cnn_1d_ptbxl",
        metrics_dir=config.evaluation.metrics_dir,
        figures_dir=config.evaluation.figures_dir,
        threshold=config.cnn.decision_threshold,
    )

    print("\n" + "=" * 60)
    print("1D-CNN Final Evaluation on Held-Out Test Set (Fold 10):")
    print("=" * 60)
    print(f"Sensitivity (Recall)    : {results['sensitivity']:.4f}")
    print(f"Specificity             : {results['specificity']:.4f}")
    print(f"Precision (PPV)         : {results['precision']:.4f}")
    print(f"F1-Score                : {results['f1_score']:.4f}")
    print(f"AUROC                   : {results['auroc']:.4f}")
    print(f"Balanced Accuracy       : {results['balanced_accuracy']:.4f}")
    print(f"Raw Accuracy            : {results['accuracy']:.4f}")
    print(f"Confusion Matrix        : {results['confusion_matrix']}")
    print("=" * 60)


if __name__ == "__main__":
    main()
