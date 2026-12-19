"""Baseline machine learning model training and evaluation using scikit-learn."""

from pathlib import Path
from typing import Any, Dict, Optional, Union
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from ami_detection.config import AppConfig, load_config
from ami_detection.data_loader import (
    get_patient_splits,
    load_ptbxl_metadata,
    map_diagnostic_labels,
)
from ami_detection.evaluate import evaluate_and_save_report
from ami_detection.features import extract_dataset_features
from ami_detection.utils import ensure_dir, set_seed


def train_baseline_model(
    config: Optional[AppConfig] = None,
    dataset_dir: Optional[Union[str, Path]] = None,
    metadata_df: Optional[pd.DataFrame] = None,
    scp_df: Optional[pd.DataFrame] = None,
    experiment_name: str = "baseline_rf",
) -> Dict[str, Any]:
    """Train and evaluate baseline scikit-learn model on extracted ECG features.

    Args:
        config: Application configuration.
        dataset_dir: Root directory of PTB-XL (or mock) dataset.
        metadata_df: Optional preloaded metadata DataFrame.
        scp_df: Optional preloaded SCP statements DataFrame.
        experiment_name: Prefix for output model and metric files.

    Returns:
        Dictionary of test set evaluation metrics.
    """
    if config is None:
        config = load_config()

    set_seed(config.project.random_seed)
    data_dir = Path(dataset_dir or config.dataset.raw_dir)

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

    print(
        f"Baseline Dataset Splits -> Train: {len(train_df)}, "
        f"Val: {len(val_df)}, Test: {len(test_df)}"
    )

    # 4. Extract features
    print("Extracting handcrafted ECG features (train)...")
    X_train, y_train, feature_names, _ = extract_dataset_features(
        train_df,
        dataset_dir=data_dir,
        sampling_rate=config.dataset.sampling_rate,
        expected_channels=len(config.dataset.leads),
        target_samples=config.dataset.expected_samples,
    )

    print("Extracting handcrafted ECG features (val)...")
    X_val, y_val, _, _ = extract_dataset_features(
        val_df,
        dataset_dir=data_dir,
        sampling_rate=config.dataset.sampling_rate,
        expected_channels=len(config.dataset.leads),
        target_samples=config.dataset.expected_samples,
    )

    print("Extracting handcrafted ECG features (test)...")
    X_test, y_test, _, _ = extract_dataset_features(
        test_df,
        dataset_dir=data_dir,
        sampling_rate=config.dataset.sampling_rate,
        expected_channels=len(config.dataset.leads),
        target_samples=config.dataset.expected_samples,
    )

    # 5. Define model pipeline (Scaler fitted on TRAIN only to prevent leakage)
    if config.baseline.model_type == "random_forest":
        clf = RandomForestClassifier(
            n_estimators=config.baseline.n_estimators,
            max_depth=config.baseline.max_depth,
            min_samples_split=config.baseline.min_samples_split,
            class_weight=config.baseline.class_weight,
            random_state=config.baseline.random_state,
            n_jobs=-1,
        )
    else:
        clf = HistGradientBoostingClassifier(
            max_iter=config.baseline.n_estimators,
            max_depth=config.baseline.max_depth,
            random_state=config.baseline.random_state,
        )

    pipeline = Pipeline([
        ("scaler", StandardScaler()),
        ("classifier", clf),
    ])

    print("Fitting baseline classifier...")
    pipeline.fit(X_train, y_train)

    # 6. Validation check
    val_probs = pipeline.predict_proba(X_val)[:, 1]

    # 7. Final Test Evaluation (Untouched until now)
    test_probs = pipeline.predict_proba(X_test)[:, 1]

    # Save trained model pipeline
    models_dir = ensure_dir("models")
    model_save_path = models_dir / f"{experiment_name}.joblib"
    joblib.dump(
        {
            "pipeline": pipeline,
            "feature_names": feature_names,
            "config": config.baseline,
        },
        model_save_path,
    )
    print(f"Model saved to: {model_save_path}")

    # Evaluate and save reports
    test_metrics = evaluate_and_save_report(
        y_true=y_test,
        y_prob=test_probs,
        experiment_name=experiment_name,
        metrics_dir=config.evaluation.metrics_dir,
        figures_dir=config.evaluation.figures_dir,
    )

    return test_metrics
