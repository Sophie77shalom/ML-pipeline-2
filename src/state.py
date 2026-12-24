"""Shared pipeline state passed across Gradio steps."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import pandas as pd


@dataclass
class PreprocessConfig:
    """Configuration captured in Step 2 (Preprocessing)."""

    target_column: str
    feature_columns: list[str]
    task_type: str  # "classification" or "regression"
    test_size: float = 0.2
    random_state: int = 42
    stratify: bool = True
    numeric_imputer: str = "median"
    categorical_imputer: str = "most_frequent"
    numeric_scaler: str = "standard"
    categorical_encoder: str = "onehot"
    select_k_best: int = 0  # 0 means keep all features
    extract_datetime_features: bool = True
    extract_text_features: bool = True
    polynomial_features: bool = False
    balance_classes: bool = False
    chronological_split: bool = False


@dataclass
class TrainedModelResult:
    """Artifacts and metrics for a single trained model."""

    name: str
    pipeline: Any
    metrics: dict[str, float]
    cv_mean: float | None = None
    cv_std: float | None = None
    cv_metric_name: str | None = None
    train_seconds: float = 0.0
    y_pred: Any = None
    y_proba: Any = None
    conformal_q90: float | None = None


@dataclass
class PipelineState:
    """Mutable session state tracking progress across the 5 pipeline steps."""

    # Step 1: Data
    dataset_name: str = ""
    raw_df: pd.DataFrame | None = None
    target_column: str | None = None
    detected_task_type: str = "classification"

    # Step 2: Preprocessing
    preprocess_config: PreprocessConfig | None = None
    preprocessor: Any = None
    X_train: pd.DataFrame | None = None
    X_test: pd.DataFrame | None = None
    y_train: pd.Series | None = None
    y_test: pd.Series | None = None
    label_encoder: Any = None
    class_names: list[str] | None = None
    transformed_feature_names: list[str] = field(default_factory=list)
    numeric_features: list[str] = field(default_factory=list)
    categorical_features: list[str] = field(default_factory=list)

    # Step 3: Training
    trained_models: dict[str, TrainedModelResult] = field(default_factory=dict)
    leaderboard_df: pd.DataFrame | None = None
    selected_model_name: str | None = None

    # Step 5: Export
    exported_model_path: str | None = None

    def step_statuses(self) -> dict[str, bool]:
        """Return completion booleans for each stage."""
        step1 = self.raw_df is not None and bool(self.target_column)
        step2 = self.X_train is not None and self.preprocessor is not None
        step3 = len(self.trained_models) > 0 and self.selected_model_name in self.trained_models
        step4 = step3  # Evaluation is available once a model is trained/selected
        step5 = self.exported_model_path is not None
        return {
            "data": step1,
            "preprocess": step2,
            "train": step3,
            "evaluate": step4,
            "export": step5,
        }
