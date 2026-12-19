"""CLI script to run 1D-CNN deep learning model training and evaluation."""

import argparse
from pathlib import Path
import sys

from ami_detection.config import load_config
from ami_detection.data_loader import create_synthetic_test_dataset
from ami_detection.train_cnn import train_cnn_model


def main() -> None:
    parser = argparse.ArgumentParser(description="Run 1D-CNN ECG model training")
    parser.add_argument("--config", type=str, default="configs/default.yaml", help="Path to YAML config")
    parser.add_argument("--mock", action="store_true", help="Run on synthetic mock dataset for verification")
    parser.add_argument("--experiment-name", type=str, default="cnn_1d_ptbxl", help="Experiment identifier")
    args = parser.parse_args()

    cfg = load_config(args.config)
    data_dir = Path(cfg.dataset.raw_dir)

    if args.mock or not (data_dir / "ptbxl_database.csv").exists():
        if not args.mock:
            print(f"[-] Real dataset not found at {data_dir.resolve()}.")
            print("[*] Automatically falling back to synthetic dataset (--mock) for pipeline verification.")
        mock_dir = Path("data/processed/synthetic_cnn")
        print(f"[*] Generating synthetic records at {mock_dir}...")
        create_synthetic_test_dataset(mock_dir, n_patients=30, records_per_patient=2, fs=cfg.dataset.sampling_rate)
        data_dir = mock_dir

    print(f"\nRunning 1D-CNN deep model with dataset directory: {data_dir.resolve()}")
    results = train_cnn_model(
        config=cfg,
        dataset_dir=data_dir,
        experiment_name=args.experiment_name,
    )

    print("\n" + "=" * 60)
    print("1D-CNN Deep Model Evaluation Summary (Held-Out Test Set):")
    print("=" * 60)
    print(f"Sensitivity (Recall)    : {results['sensitivity']:.4f}")
    print(f"Specificity             : {results['specificity']:.4f}")
    print(f"Precision (PPV)         : {results['precision']:.4f}")
    print(f"F1-Score                : {results['f1_score']:.4f}")
    print(f"AUROC                   : {results['auroc']:.4f}")
    print(f"Balanced Accuracy       : {results['balanced_accuracy']:.4f}")
    print(f"Raw Accuracy            : {results['accuracy']:.4f} (Caution: Misleading under class imbalance)")
    print(f"Confusion Matrix        : {results['confusion_matrix']}")
    print(f"Metrics saved to        : {cfg.evaluation.metrics_dir}/{args.experiment_name}_metrics.json")
    print(f"Plots saved to          : {cfg.evaluation.figures_dir}/{args.experiment_name}_*.png")
    print("=" * 60)


if __name__ == "__main__":
    main()
