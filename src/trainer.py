"""Model selection, cross-validation, and leaderboard generation."""

from __future__ import annotations

import time
from typing import Callable

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import (
    GradientBoostingClassifier,
    GradientBoostingRegressor,
    RandomForestClassifier,
    RandomForestRegressor,
    StackingClassifier,
    StackingRegressor,
    VotingClassifier,
    VotingRegressor,
)
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    r2_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import KFold, StratifiedKFold, TimeSeriesSplit, cross_val_score
from sklearn.neural_network import MLPClassifier, MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC, SVR

from src.state import PipelineState, TrainedModelResult


def get_available_models(
    task_type: str,
    seed: int = 42,
    balance_classes: bool = False,
) -> dict[str, Callable[[], object]]:
    """Return available estimator factories for the given task type."""
    cw = "balanced" if balance_classes else None
    if task_type == "classification":
        models: dict[str, Callable[[], object]] = {
            "Logistic Regression": lambda: LogisticRegression(max_iter=1000, class_weight=cw, random_state=seed),
            "Random Forest": lambda: RandomForestClassifier(n_estimators=150, class_weight=cw, random_state=seed),
            "Gradient Boosting": lambda: GradientBoostingClassifier(random_state=seed),
            "SVM (RBF)": lambda: SVC(probability=True, class_weight=cw, random_state=seed),
            "MLP Neural Net": lambda: MLPClassifier(hidden_layer_sizes=(64, 32), max_iter=400, random_state=seed),
        }
        try:
            from xgboost import XGBClassifier

            models["XGBoost"] = lambda: XGBClassifier(
                n_estimators=150,
                learning_rate=0.08,
                max_depth=5,
                random_state=seed,
                eval_metric="logloss",
                n_jobs=1,
            )
        except ImportError:
            pass
        try:
            from lightgbm import LGBMClassifier

            models["LightGBM"] = lambda: LGBMClassifier(
                n_estimators=150,
                learning_rate=0.08,
                class_weight=cw,
                random_state=seed,
                verbose=-1,
                n_jobs=1,
            )
        except ImportError:
            pass
        return models

    models = {
        "Ridge Regression": lambda: Ridge(random_state=seed),
        "Random Forest Regressor": lambda: RandomForestRegressor(n_estimators=150, random_state=seed),
        "Gradient Boosting Regressor": lambda: GradientBoostingRegressor(random_state=seed),
        "SVR (RBF)": lambda: SVR(),
        "MLP Regressor": lambda: MLPRegressor(hidden_layer_sizes=(64, 32), max_iter=500, random_state=seed),
    }
    try:
        from xgboost import XGBRegressor

        models["XGBoost Regressor"] = lambda: XGBRegressor(
            n_estimators=150,
            learning_rate=0.08,
            max_depth=5,
            random_state=seed,
            n_jobs=1,
        )
    except ImportError:
        pass
    try:
        from lightgbm import LGBMRegressor

        models["LightGBM Regressor"] = lambda: LGBMRegressor(
            n_estimators=150,
            learning_rate=0.08,
            random_state=seed,
            verbose=-1,
            n_jobs=1,
        )
    except ImportError:
        pass
    return models


def default_selected_models(task_type: str) -> list[str]:
    """Default 3 diverse models for quick training comparison."""
    if task_type == "classification":
        return ["Logistic Regression", "Random Forest", "Gradient Boosting"]
    return ["Ridge Regression", "Random Forest Regressor", "Gradient Boosting Regressor"]


def get_primary_metrics(task_type: str) -> list[str]:
    """Return ranking metric choices for the task type."""
    if task_type == "classification":
        return ["F1 (weighted)", "Accuracy", "ROC AUC"]
    return ["R2", "RMSE", "MAE"]


def _compute_classification_metrics(y_true: pd.Series, y_pred: np.ndarray, y_proba: np.ndarray | None) -> dict[str, float]:
    metrics: dict[str, float] = {
        "Accuracy": float(accuracy_score(y_true, y_pred)),
        "Precision": float(precision_score(y_true, y_pred, average="weighted", zero_division=0)),
        "Recall": float(recall_score(y_true, y_pred, average="weighted", zero_division=0)),
        "F1 (weighted)": float(f1_score(y_true, y_pred, average="weighted", zero_division=0)),
    }
    if y_proba is not None:
        try:
            n_classes = y_proba.shape[1]
            if n_classes == 2:
                metrics["ROC AUC"] = float(roc_auc_score(y_true, y_proba[:, 1]))
            else:
                metrics["ROC AUC"] = float(roc_auc_score(y_true, y_proba, multi_class="ovr", average="weighted"))
        except Exception:
            metrics["ROC AUC"] = float("nan")
    else:
        metrics["ROC AUC"] = float("nan")
    return metrics


def _compute_regression_metrics(y_true: pd.Series, y_pred: np.ndarray) -> dict[str, float]:
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    mae = float(mean_absolute_error(y_true, y_pred))
    r2 = float(r2_score(y_true, y_pred))
    non_zero = np.abs(y_true.to_numpy()) > 1e-8
    if np.any(non_zero):
        mape = float(np.mean(np.abs((y_true.to_numpy()[non_zero] - y_pred[non_zero]) / y_true.to_numpy()[non_zero])) * 100.0)
    else:
        mape = float("nan")
    return {
        "R2": r2,
        "RMSE": rmse,
        "MAE": mae,
        "MAPE %": mape,
    }


def _cv_scoring_spec(task_type: str, primary_metric: str, n_classes: int) -> tuple[str, bool]:
    """Return (sklearn_scoring_str, negate_score)."""
    if task_type == "classification":
        if primary_metric == "Accuracy":
            return "accuracy", False
        if primary_metric == "ROC AUC":
            return ("roc_auc" if n_classes == 2 else "roc_auc_ovr_weighted"), False
        return "f1_weighted", False
    if primary_metric == "RMSE":
        return "neg_root_mean_squared_error", True
    if primary_metric == "MAE":
        return "neg_mean_absolute_error", True
    return "r2", False


def create_leaderboard_figure(leaderboard_df: pd.DataFrame, primary_metric: str) -> plt.Figure:
    """Plot horizontal bar chart comparing trained models on the primary metric."""
    fig, ax = plt.subplots(figsize=(9, max(3.2, 0.65 * len(leaderboard_df) + 1.4)))
    fig.patch.set_facecolor("#ffffff")

    plot_df = leaderboard_df.dropna(subset=[primary_metric]).copy()
    if plot_df.empty:
        ax.text(0.5, 0.5, f"No valid values for {primary_metric}.", ha="center", va="center")
        ax.set_axis_off()
        return fig

    plot_df = plot_df.iloc[::-1]
    colors = ["#2563eb" if i < len(plot_df) - 1 else "#059669" for i in range(len(plot_df))]
    bars = ax.barh(plot_df["Model"], plot_df[primary_metric], color=colors, alpha=0.9)
    ax.set_title(f"Model Comparison ({primary_metric})", fontsize=11, fontweight="bold")
    ax.set_xlabel(primary_metric)
    ax.grid(axis="x", linestyle="--", alpha=0.35)

    for bar in bars:
        width = bar.get_width()
        ax.annotate(
            f"{width:.4f}",
            xy=(width, bar.get_y() + bar.get_height() / 2),
            xytext=(4, 0),
            textcoords="offset points",
            va="center",
            fontsize=8.5,
        )

    ax.margins(x=0.18)
    fig.tight_layout()
    return fig


def train_and_compare_models(
    state: PipelineState,
    selected_model_names: list[str],
    cv_folds: int = 5,
    primary_metric: str | None = None,
) -> tuple[pd.DataFrame, plt.Figure, list[str], str]:
    """Train each selected model inside a full preprocessing+estimator Pipeline."""
    if state.X_train is None or state.y_train is None or state.preprocessor is None:
        raise ValueError("Preprocessing is not complete. Run Step 2 first.")
    if not selected_model_names:
        raise ValueError("Select at least one model to train.")

    task_type = state.detected_task_type
    seed = state.preprocess_config.random_state if state.preprocess_config else 42
    balance_classes = state.preprocess_config.balance_classes if state.preprocess_config else False
    available = get_available_models(task_type, seed=seed, balance_classes=balance_classes)

    if primary_metric is None:
        primary_metric = get_primary_metrics(task_type)[0]

    n_classes = len(state.class_names) if state.class_names else 2
    cv_scoring, negate_cv = _cv_scoring_spec(task_type, primary_metric, n_classes)

    cv_splitter = None
    chronological = state.preprocess_config.chronological_split if state.preprocess_config else False
    if cv_folds and cv_folds >= 2:
        if chronological:
            actual_folds = min(cv_folds, max(2, len(state.y_train) // 5))
            if actual_folds >= 2:
                cv_splitter = TimeSeriesSplit(n_splits=actual_folds)
        elif task_type == "classification":
            min_count = int(state.y_train.value_counts().min())
            actual_folds = min(cv_folds, min_count)
            if actual_folds >= 2:
                cv_splitter = StratifiedKFold(n_splits=actual_folds, shuffle=True, random_state=seed)
        else:
            actual_folds = min(cv_folds, len(state.y_train))
            if actual_folds >= 2:
                cv_splitter = KFold(n_splits=actual_folds, shuffle=True, random_state=seed)

    results: dict[str, TrainedModelResult] = {}
    rows: list[dict[str, object]] = []
    errors: list[str] = []

    for model_name in selected_model_names:
        factory = available.get(model_name)
        if factory is None:
            errors.append(f"{model_name}: unavailable in current environment")
            continue

        pipe = Pipeline(
            [
                ("preprocessor", clone(state.preprocessor)),
                ("model", factory()),
            ]
        )

        start = time.perf_counter()
        cv_mean: float | None = None
        cv_std: float | None = None
        if cv_splitter is not None:
            try:
                scores = cross_val_score(pipe, state.X_train, state.y_train, cv=cv_splitter, scoring=cv_scoring)
                if negate_cv:
                    scores = -scores
                cv_mean = float(np.mean(scores))
                cv_std = float(np.std(scores))
            except Exception:
                cv_mean = None
                cv_std = None

        pipe.fit(state.X_train, state.y_train)
        elapsed = time.perf_counter() - start

        y_pred = pipe.predict(state.X_test)
        y_proba = None
        if task_type == "classification" and hasattr(pipe, "predict_proba"):
            try:
                y_proba = pipe.predict_proba(state.X_test)
            except Exception:
                y_proba = None

        conformal_q90 = None
        if task_type == "classification":
            metrics = _compute_classification_metrics(state.y_test, y_pred, y_proba)
        else:
            metrics = _compute_regression_metrics(state.y_test, y_pred)
            conformal_q90 = float(
                np.quantile(np.abs(np.asarray(state.y_test, dtype=float) - np.asarray(y_pred, dtype=float)), 0.90)
            )

        results[model_name] = TrainedModelResult(
            name=model_name,
            pipeline=pipe,
            metrics=metrics,
            cv_mean=cv_mean,
            cv_std=cv_std,
            cv_metric_name=primary_metric if cv_mean is not None else None,
            train_seconds=elapsed,
            y_pred=y_pred,
            y_proba=y_proba,
            conformal_q90=conformal_q90,
        )

        row: dict[str, object] = {"Model": model_name}
        for k, v in metrics.items():
            row[k] = round(v, 4) if not np.isnan(v) else np.nan
        if cv_mean is not None:
            row["CV Mean"] = round(cv_mean, 4)
            row["CV Std"] = round(cv_std or 0.0, 4)
        row["Train (s)"] = round(elapsed, 3)
        rows.append(row)

    if not rows:
        raise RuntimeError("No models trained successfully. " + "; ".join(errors))

    leaderboard_df = pd.DataFrame(rows)
    ascending = primary_metric in ("RMSE", "MAE")
    leaderboard_df = leaderboard_df.sort_values(by=primary_metric, ascending=ascending, na_position="last").reset_index(
        drop=True
    )

    best_model = str(leaderboard_df.iloc[0]["Model"])
    state.trained_models = results
    state.leaderboard_df = leaderboard_df
    state.selected_model_name = best_model
    state.exported_model_path = None

    fig = create_leaderboard_figure(leaderboard_df, primary_metric)
    trained_names = leaderboard_df["Model"].tolist()

    best_score = leaderboard_df.iloc[0][primary_metric]
    summary_md = (
        f"### Training Complete ({len(trained_names)} model{'s' if len(trained_names) != 1 else ''})\n"
        f"- **Best Model:** `{best_model}` ({primary_metric}: `{best_score}`)\n"
        f"- **CV Folds:** `{cv_folds if cv_splitter is not None else 'Skipped'}`"
    )
    if errors:
        summary_md += "\n- **Warnings:** " + "; ".join(errors)

    return leaderboard_df, fig, trained_names, summary_md


def _rebuild_leaderboard(state: PipelineState, primary_metric: str) -> tuple[pd.DataFrame, plt.Figure, list[str]]:
    """Rebuild sorted leaderboard DataFrame and chart from state.trained_models."""
    rows: list[dict[str, object]] = []
    for model_name, res in state.trained_models.items():
        row: dict[str, object] = {"Model": model_name}
        for k, v in res.metrics.items():
            row[k] = round(v, 4) if not np.isnan(v) else np.nan
        if res.cv_mean is not None:
            row["CV Mean"] = round(res.cv_mean, 4)
            row["CV Std"] = round(res.cv_std or 0.0, 4)
        row["Train (s)"] = round(res.train_seconds, 3)
        rows.append(row)

    leaderboard_df = pd.DataFrame(rows)
    ascending = primary_metric in ("RMSE", "MAE")
    leaderboard_df = leaderboard_df.sort_values(by=primary_metric, ascending=ascending, na_position="last").reset_index(
        drop=True
    )
    state.leaderboard_df = leaderboard_df
    state.selected_model_name = str(leaderboard_df.iloc[0]["Model"])
    fig = create_leaderboard_figure(leaderboard_df, primary_metric)
    return leaderboard_df, fig, leaderboard_df["Model"].tolist()


def tune_top_model_with_optuna(
    state: PipelineState,
    base_model_name: str,
    cv_folds: int = 3,
    primary_metric: str | None = None,
    n_trials: int = 12,
) -> tuple[pd.DataFrame, plt.Figure, list[str], str]:
    """Run Optuna hyperparameter search on a supported base model and add to leaderboard."""
    import optuna

    optuna.logging.set_verbosity(optuna.logging.WARNING)

    if state.X_train is None or state.y_train is None or state.preprocessor is None:
        raise ValueError("Run Step 2 before tuning.")

    task_type = state.detected_task_type
    seed = state.preprocess_config.random_state if state.preprocess_config else 42
    cw = "balanced" if (state.preprocess_config and state.preprocess_config.balance_classes) else None
    if primary_metric is None:
        primary_metric = get_primary_metrics(task_type)[0]

    n_classes = len(state.class_names) if state.class_names else 2
    cv_scoring, negate_cv = _cv_scoring_spec(task_type, primary_metric, n_classes)
    actual_folds = max(2, min(cv_folds or 3, 5))
    if task_type == "classification":
        actual_folds = min(actual_folds, int(state.y_train.value_counts().min()))
        cv_splitter = StratifiedKFold(n_splits=max(2, actual_folds), shuffle=True, random_state=seed)
    else:
        cv_splitter = KFold(n_splits=actual_folds, shuffle=True, random_state=seed)

    def _make_estimator(trial: optuna.Trial):
        if "Random Forest" in base_model_name:
            params = {
                "n_estimators": trial.suggest_int("n_estimators", 80, 260, step=30),
                "max_depth": trial.suggest_int("max_depth", 3, 18),
                "min_samples_split": trial.suggest_int("min_samples_split", 2, 10),
                "random_state": seed,
            }
            return (
                RandomForestClassifier(class_weight=cw, **params)
                if task_type == "classification"
                else RandomForestRegressor(**params)
            )
        if "Gradient Boosting" in base_model_name:
            params = {
                "n_estimators": trial.suggest_int("n_estimators", 60, 220, step=40),
                "learning_rate": trial.suggest_float("learning_rate", 0.02, 0.25, log=True),
                "max_depth": trial.suggest_int("max_depth", 2, 6),
                "random_state": seed,
            }
            return (
                GradientBoostingClassifier(**params)
                if task_type == "classification"
                else GradientBoostingRegressor(**params)
            )
        if "Logistic Regression" in base_model_name:
            c_val = trial.suggest_float("C", 0.01, 20.0, log=True)
            return LogisticRegression(C=c_val, max_iter=1000, class_weight=cw, random_state=seed)
        if "Ridge" in base_model_name:
            alpha = trial.suggest_float("alpha", 0.01, 50.0, log=True)
            return Ridge(alpha=alpha, random_state=seed)
        # Fallback: tune Random Forest
        return (
            RandomForestClassifier(
                n_estimators=trial.suggest_int("n_estimators", 80, 220, step=35),
                max_depth=trial.suggest_int("max_depth", 4, 16),
                class_weight=cw,
                random_state=seed,
            )
            if task_type == "classification"
            else RandomForestRegressor(
                n_estimators=trial.suggest_int("n_estimators", 80, 220, step=35),
                max_depth=trial.suggest_int("max_depth", 4, 16),
                random_state=seed,
            )
        )

    def _objective(trial: optuna.Trial) -> float:
        pipe = Pipeline([("preprocessor", clone(state.preprocessor)), ("model", _make_estimator(trial))])
        scores = cross_val_score(pipe, state.X_train, state.y_train, cv=cv_splitter, scoring=cv_scoring)
        val = float(np.mean(scores))
        return -val if negate_cv else val

    direction = "minimize" if negate_cv else "maximize"
    study = optuna.create_study(direction=direction, sampler=optuna.samplers.TPESampler(seed=seed))
    start = time.perf_counter()
    study.optimize(_objective, n_trials=max(3, int(n_trials)))

    best_est = _make_estimator(study.best_trial)
    best_pipe = Pipeline([("preprocessor", clone(state.preprocessor)), ("model", best_est)])
    best_pipe.fit(state.X_train, state.y_train)
    elapsed = time.perf_counter() - start

    y_pred = best_pipe.predict(state.X_test)
    y_proba = best_pipe.predict_proba(state.X_test) if (task_type == "classification" and hasattr(best_pipe, "predict_proba")) else None
    metrics = (
        _compute_classification_metrics(state.y_test, y_pred, y_proba)
        if task_type == "classification"
        else _compute_regression_metrics(state.y_test, y_pred)
    )

    tuned_name = f"Tuned {base_model_name}"
    state.trained_models[tuned_name] = TrainedModelResult(
        name=tuned_name,
        pipeline=best_pipe,
        metrics=metrics,
        cv_mean=float(study.best_value),
        cv_std=0.0,
        cv_metric_name=primary_metric,
        train_seconds=elapsed,
        y_pred=y_pred,
        y_proba=y_proba,
    )

    lb_df, fig, trained_names = _rebuild_leaderboard(state, primary_metric)
    summary_md = (
        f"### Optuna Tuning Complete (`{tuned_name}`)\n"
        f"- **Trials:** `{n_trials}` | **Best CV {primary_metric}:** `{study.best_value:.4f}`\n"
        f"- **Best Params:** `{study.best_params}`"
    )
    return lb_df, fig, trained_names, summary_md


def build_ensemble_model(
    state: PipelineState,
    primary_metric: str | None = None,
    strategy: str = "voting",
) -> tuple[pd.DataFrame, plt.Figure, list[str], str]:
    """Combine the top 2-3 trained models into a Voting or Stacking ensemble."""
    if len(state.trained_models) < 2 or state.leaderboard_df is None:
        raise ValueError("Train at least 2 models before building an ensemble.")

    task_type = state.detected_task_type
    seed = state.preprocess_config.random_state if state.preprocess_config else 42
    if primary_metric is None:
        primary_metric = get_primary_metrics(task_type)[0]

    top_names = [
        n for n in state.leaderboard_df["Model"].tolist()
        if not n.startswith("Ensemble")
    ][:3]
    estimators = [(f"m{i}", clone(state.trained_models[n].pipeline.named_steps["model"])) for i, n in enumerate(top_names)]

    if task_type == "classification":
        if strategy == "stacking":
            ens = StackingClassifier(estimators=estimators, final_estimator=LogisticRegression(max_iter=1000, random_state=seed), cv=3)
        else:
            ens = VotingClassifier(estimators=estimators, voting="soft")
    else:
        if strategy == "stacking":
            ens = StackingRegressor(estimators=estimators, final_estimator=Ridge(random_state=seed), cv=3)
        else:
            ens = VotingRegressor(estimators=estimators)

    pipe = Pipeline([("preprocessor", clone(state.preprocessor)), ("model", ens)])
    start = time.perf_counter()
    pipe.fit(state.X_train, state.y_train)
    elapsed = time.perf_counter() - start

    y_pred = pipe.predict(state.X_test)
    y_proba = pipe.predict_proba(state.X_test) if (task_type == "classification" and hasattr(pipe, "predict_proba")) else None
    metrics = (
        _compute_classification_metrics(state.y_test, y_pred, y_proba)
        if task_type == "classification"
        else _compute_regression_metrics(state.y_test, y_pred)
    )

    ens_name = f"Ensemble ({strategy.title()})"
    state.trained_models[ens_name] = TrainedModelResult(
        name=ens_name,
        pipeline=pipe,
        metrics=metrics,
        train_seconds=elapsed,
        y_pred=y_pred,
        y_proba=y_proba,
    )

    lb_df, fig, trained_names = _rebuild_leaderboard(state, primary_metric)
    summary_md = (
        f"### Ensemble Built (`{ens_name}`)\n"
        f"- **Combined Models:** `{', '.join(top_names)}`\n"
        f"- **{primary_metric}:** `{metrics.get(primary_metric, float('nan')):.4f}`"
    )
    return lb_df, fig, trained_names, summary_md


def calibrate_selected_model(
    state: PipelineState,
    model_name: str,
    primary_metric: str | None = None,
    method: str = "sigmoid",
) -> tuple[pd.DataFrame, plt.Figure, list[str], str]:
    """Wrap a trained classifier in CalibratedClassifierCV and add to leaderboard."""
    from sklearn.calibration import CalibratedClassifierCV

    if state.detected_task_type != "classification":
        raise ValueError("Probability calibration is only applicable to classification tasks.")
    if model_name not in state.trained_models:
        raise ValueError(f"Model '{model_name}' has not been trained yet.")
    if primary_metric is None:
        primary_metric = get_primary_metrics("classification")[0]

    base_est = clone(state.trained_models[model_name].pipeline.named_steps["model"])
    cal_est = CalibratedClassifierCV(estimator=base_est, method=method, cv=3)
    pipe = Pipeline([("preprocessor", clone(state.preprocessor)), ("model", cal_est)])

    start = time.perf_counter()
    pipe.fit(state.X_train, state.y_train)
    elapsed = time.perf_counter() - start

    y_pred = pipe.predict(state.X_test)
    y_proba = pipe.predict_proba(state.X_test)
    metrics = _compute_classification_metrics(state.y_test, y_pred, y_proba)

    cal_name = f"Calibrated {model_name}"
    state.trained_models[cal_name] = TrainedModelResult(
        name=cal_name,
        pipeline=pipe,
        metrics=metrics,
        train_seconds=elapsed,
        y_pred=y_pred,
        y_proba=y_proba,
    )

    lb_df, fig, trained_names = _rebuild_leaderboard(state, primary_metric)
    summary_md = (
        f"### Probability Calibration Complete (`{cal_name}`)\n"
        f"- **Method:** `{method}` | **{primary_metric}:** `{metrics.get(primary_metric, float('nan')):.4f}`"
    )
    return lb_df, fig, trained_names, summary_md


def create_interactive_leaderboard_plot(leaderboard_df: pd.DataFrame, primary_metric: str):
    """Create an interactive Plotly bar chart comparing trained models."""
    import plotly.graph_objects as go

    plot_df = leaderboard_df.dropna(subset=[primary_metric]).copy().iloc[::-1]
    colors = ["#2563eb" if i < len(plot_df) - 1 else "#059669" for i in range(len(plot_df))]
    fig = go.Figure(
        go.Bar(
            x=plot_df[primary_metric],
            y=plot_df["Model"],
            orientation="h",
            marker_color=colors,
            text=[f"{v:.4f}" for v in plot_df[primary_metric]],
            textposition="outside",
        )
    )
    fig.update_layout(
        title=f"Interactive Model Comparison ({primary_metric})",
        xaxis_title=primary_metric,
        template="plotly_white",
        height=max(320, 60 * len(plot_df) + 120),
        margin=dict(l=20, r=40, t=50, b=30),
    )
    return fig
