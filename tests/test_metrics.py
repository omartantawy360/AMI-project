"""Unit tests for evaluation metrics calculation."""

import numpy as np
import pytest

from ami_detection.evaluate import compute_classification_metrics


def test_metrics_perfect_predictions():
    """Verify metrics on a perfect classifier."""
    y_true = np.array([0, 0, 0, 1, 1, 1], dtype=np.int32)
    y_prob = np.array([0.1, 0.2, 0.05, 0.9, 0.85, 0.95], dtype=np.float64)

    m = compute_classification_metrics(y_true, y_prob, threshold=0.5)
    assert m["accuracy"] == 1.0
    assert m["sensitivity"] == 1.0
    assert m["specificity"] == 1.0
    assert m["precision"] == 1.0
    assert m["f1_score"] == 1.0
    assert m["auroc"] == 1.0
    assert m["confusion_matrix"]["true_positives"] == 3
    assert m["confusion_matrix"]["true_negatives"] == 3
    assert m["confusion_matrix"]["false_positives"] == 0
    assert m["confusion_matrix"]["false_negatives"] == 0


def test_metrics_inverted_predictions():
    """Verify sensitivity and specificity on inverted predictions."""
    y_true = np.array([0, 0, 1, 1], dtype=np.int32)
    y_prob = np.array([0.9, 0.8, 0.1, 0.2], dtype=np.float64)

    m = compute_classification_metrics(y_true, y_prob, threshold=0.5)
    assert m["sensitivity"] == 0.0
    assert m["specificity"] == 0.0
    assert m["accuracy"] == 0.0
    assert m["confusion_matrix"]["false_negatives"] == 2
    assert m["confusion_matrix"]["false_positives"] == 2


def test_metrics_class_imbalance_prevalence():
    """Verify prevalence and class counts under imbalance."""
    y_true = np.array([0] * 90 + [1] * 10, dtype=np.int32)
    y_prob = np.full(100, 0.1)

    m = compute_classification_metrics(y_true, y_prob, threshold=0.5)
    assert m["total_records"] == 100
    assert m["positive_count"] == 10
    assert m["negative_count"] == 90
    assert pytest.approx(m["prevalence"]) == 0.10
    # Naive all-negative predictions yield 90% accuracy but 0% sensitivity
    assert m["accuracy"] == 0.90
    assert m["sensitivity"] == 0.0
