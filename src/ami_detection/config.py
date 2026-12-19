"""Configuration loading and management module."""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional
import yaml


@dataclass
class ProjectConfig:
    name: str = "wearable-ami-detection"
    version: str = "0.1.0"
    random_seed: int = 42
    device: str = "cpu"


@dataclass
class DatasetConfig:
    raw_dir: str = "data/raw/ptb-xl-a-large-publicly-available-electrocardiography-dataset-1.0.3"
    processed_dir: str = "data/processed"
    sampling_rate: int = 100
    record_duration_seconds: float = 10.0
    expected_samples: int = 1000
    leads: List[str] = field(default_factory=lambda: [
        "I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6"
    ])


@dataclass
class PreprocessingConfig:
    apply_bandpass: bool = True
    lowcut_hz: float = 0.5
    highcut_hz: float = 40.0
    filter_order: int = 4
    apply_notch: bool = False
    notch_freq_hz: float = 50.0
    notch_q: float = 30.0
    normalize_per_record: bool = True
    handle_missing: str = "zero_fill"
    max_missing_ratio: float = 0.1


@dataclass
class LabelingConfig:
    task: str = "ami_vs_norm"
    positive_label: str = "MI"
    negative_label: str = "NORM"
    min_confidence: float = 50.0
    train_folds: List[int] = field(default_factory=lambda: [1, 2, 3, 4, 5, 6, 7, 8])
    val_folds: List[int] = field(default_factory=lambda: [9])
    test_folds: List[int] = field(default_factory=lambda: [10])


@dataclass
class BaselineConfig:
    model_type: str = "random_forest"
    n_estimators: int = 100
    max_depth: int = 10
    min_samples_split: int = 5
    class_weight: str = "balanced"
    random_state: int = 42


@dataclass
class CNNConfig:
    in_channels: int = 12
    seq_len: int = 1000
    base_channels: int = 32
    dropout: float = 0.3
    learning_rate: float = 0.001
    weight_decay: float = 0.0001
    batch_size: int = 32
    max_epochs: int = 25
    early_stopping_patience: int = 5
    decision_threshold: float = 0.5


@dataclass
class EvaluationConfig:
    metrics_dir: str = "reports/metrics"
    figures_dir: str = "reports/figures"
    save_plots: bool = True


@dataclass
class AppConfig:
    project: ProjectConfig = field(default_factory=ProjectConfig)
    dataset: DatasetConfig = field(default_factory=DatasetConfig)
    preprocessing: PreprocessingConfig = field(default_factory=PreprocessingConfig)
    labeling: LabelingConfig = field(default_factory=LabelingConfig)
    baseline: BaselineConfig = field(default_factory=BaselineConfig)
    cnn: CNNConfig = field(default_factory=CNNConfig)
    evaluation: EvaluationConfig = field(default_factory=EvaluationConfig)
    raw_dict: Dict[str, Any] = field(default_factory=dict)


def load_config(config_path: Optional[str] = None) -> AppConfig:
    """Load configuration from a YAML file, falling back to configs/default.yaml or defaults."""
    if config_path is None:
        default_file = Path("configs/default.yaml")
        if default_file.exists():
            config_path = str(default_file)

    if config_path and Path(config_path).exists():
        with open(config_path, "r", encoding="utf-8") as f:
            data = yaml.safe_load(f) or {}
    else:
        data = {}

    return AppConfig(
        project=ProjectConfig(**data.get("project", {})),
        dataset=DatasetConfig(**data.get("dataset", {})),
        preprocessing=PreprocessingConfig(**data.get("preprocessing", {})),
        labeling=LabelingConfig(**data.get("labeling", {})),
        baseline=BaselineConfig(**data.get("baseline", {})),
        cnn=CNNConfig(**data.get("cnn", {})),
        evaluation=EvaluationConfig(**data.get("evaluation", {})),
        raw_dict=data,
    )
