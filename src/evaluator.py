"""Model evaluation metrics, diagnostic plots, and error analysis."""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.inspection import PartialDependenceDisplay, permutation_importance
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    classification_report,
    confusion_matrix,
    roc_auc_score,
    roc_curve,
)
from sklearn.preprocessing import label_binarize

from src.state import PipelineState, TrainedModelResult


def _extract_feature_importances(
    result: TrainedModelResult,
    fallback_names: list[str],
    X_test: pd.DataFrame | None = None,
    y_test: pd.Series | None = None,
) -> pd.DataFrame | None:
    """Extract top feature importances, coefficients, or permutation importances."""
    pipe = result.pipeline
    model = pipe.named_steps.get("model")
    preprocessor = pipe.named_steps.get("preprocessor")

    try:
        names = list(preprocessor.get_feature_names_out())
    except Exception:
        names = fallback_names

    importances: np.ndarray | None = None
    if hasattr(model, "feature_importances_"):
        importances = np.asarray(model.feature_importances_, dtype=float)
    elif hasattr(model, "coef_"):
        coef = np.asarray(model.coef_, dtype=float)
        importances = np.mean(np.abs(coef), axis=0) if coef.ndim > 1 else np.abs(coef)
    elif X_test is not None and y_test is not None and len(X_test) > 0:
        try:
            perm = permutation_importance(pipe, X_test.head(200), y_test.head(200), n_repeats=5, random_state=42)
            importances = np.asarray(perm.importances_mean, dtype=float)
            names = list(X_test.columns)
        except Exception:
            importances = None

    if importances is None or len(importances) == 0:
        return None
    if len(names) != len(importances):
        names = [f"feature_{i}" for i in range(len(importances))]

    df_imp = pd.DataFrame({"Feature": names, "Importance": importances})
    return df_imp.sort_values("Importance", ascending=False).head(12).reset_index(drop=True)


def _create_classification_diagnostics(
    state: PipelineState,
    result: TrainedModelResult,
) -> plt.Figure:
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.4))
    fig.patch.set_facecolor("#ffffff")

    y_true = state.y_test
    y_pred = result.y_pred
    labels = state.class_names or [str(i) for i in sorted(np.unique(y_true))]

    # 1. Confusion matrix
    cm = confusion_matrix(y_true, y_pred)
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=labels)
    disp.plot(ax=axes[0], cmap="Blues", colorbar=False)
    axes[0].set_title(f"Confusion Matrix\n{result.name}", fontsize=10.5, fontweight="bold")
    axes[0].tick_params(axis="x", rotation=25)

    # 2. ROC Curve
    ax_roc = axes[1]
    if result.y_proba is not None:
        n_classes = result.y_proba.shape[1]
        if n_classes == 2:
            fpr, tpr, _ = roc_curve(y_true, result.y_proba[:, 1])
            auc_val = roc_auc_score(y_true, result.y_proba[:, 1])
            ax_roc.plot(fpr, tpr, color="#2563eb", lw=2, label=f"AUC = {auc_val:.3f}")
        else:
            y_bin = label_binarize(y_true, classes=list(range(n_classes)))
            for idx in range(min(n_classes, 5)):
                fpr, tpr, _ = roc_curve(y_bin[:, idx], result.y_proba[:, idx])
                auc_val = roc_auc_score(y_bin[:, idx], result.y_proba[:, idx])
                ax_roc.plot(fpr, tpr, lw=1.6, label=f"{labels[idx]} (AUC={auc_val:.2f})")
        ax_roc.plot([0, 1], [0, 1], "k--", alpha=0.5)
        ax_roc.set_xlabel("False Positive Rate")
        ax_roc.set_ylabel("True Positive Rate")
        ax_roc.set_title("ROC Curve", fontsize=10.5, fontweight="bold")
        ax_roc.legend(loc="lower right", fontsize=8)
        ax_roc.grid(alpha=0.3)
    else:
        ax_roc.text(0.5, 0.5, "Probability estimates\nnot available for this model.", ha="center", va="center")
        ax_roc.set_axis_off()

    # 3. Feature importances
    ax_imp = axes[2]
    imp_df = _extract_feature_importances(result, state.transformed_feature_names, state.X_test, state.y_test)
    if imp_df is not None and not imp_df.empty:
        plot_df = imp_df.iloc[::-1]
        ax_imp.barh(plot_df["Feature"], plot_df["Importance"], color="#10b981", alpha=0.88)
        ax_imp.set_title("Top Feature Importances", fontsize=10.5, fontweight="bold")
        ax_imp.set_xlabel("Importance / |Coef|")
        ax_imp.tick_params(axis="y", labelsize=8)
        ax_imp.grid(axis="x", linestyle="--", alpha=0.35)
    else:
        ax_imp.text(0.5, 0.5, "Feature importances not\nexposed by this estimator.", ha="center", va="center")
        ax_imp.set_axis_off()

    fig.tight_layout()
    return fig


def _create_regression_diagnostics(
    state: PipelineState,
    result: TrainedModelResult,
) -> plt.Figure:
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.4))
    fig.patch.set_facecolor("#ffffff")

    y_true = np.asarray(state.y_test, dtype=float)
    y_pred = np.asarray(result.y_pred, dtype=float)
    residuals = y_true - y_pred

    # 1. Actual vs Predicted
    ax1 = axes[0]
    ax1.scatter(y_true, y_pred, alpha=0.65, color="#2563eb", edgecolors="#1e40af", s=28)
    lims = [min(y_true.min(), y_pred.min()), max(y_true.max(), y_pred.max())]
    ax1.plot(lims, lims, "r--", lw=1.5, label="Ideal (y = x)")
    ax1.set_xlabel("Actual")
    ax1.set_ylabel("Predicted")
    ax1.set_title(f"Actual vs Predicted\n{result.name}", fontsize=10.5, fontweight="bold")
    ax1.legend(fontsize=8)
    ax1.grid(alpha=0.3)

    # 2. Residuals vs Predicted
    ax2 = axes[1]
    ax2.scatter(y_pred, residuals, alpha=0.65, color="#f59e0b", edgecolors="#b45309", s=28)
    ax2.axhline(0, color="black", linestyle="--", lw=1.4)
    ax2.set_xlabel("Predicted")
    ax2.set_ylabel("Residual (Actual - Predicted)")
    ax2.set_title("Residuals vs Predicted", fontsize=10.5, fontweight="bold")
    ax2.grid(alpha=0.3)

    # 3. Feature importances
    ax3 = axes[2]
    imp_df = _extract_feature_importances(result, state.transformed_feature_names, state.X_test, state.y_test)
    if imp_df is not None and not imp_df.empty:
        plot_df = imp_df.iloc[::-1]
        ax3.barh(plot_df["Feature"], plot_df["Importance"], color="#10b981", alpha=0.88)
        ax3.set_title("Top Feature Importances", fontsize=10.5, fontweight="bold")
        ax3.set_xlabel("Importance / |Coef|")
        ax3.tick_params(axis="y", labelsize=8)
        ax3.grid(axis="x", linestyle="--", alpha=0.35)
    else:
        ax3.text(0.5, 0.5, "Feature importances not\nexposed by this estimator.", ha="center", va="center")
        ax3.set_axis_off()

    fig.tight_layout()
    return fig


def evaluate_selected_model(
    state: PipelineState,
    model_name: str,
) -> tuple[str, plt.Figure, pd.DataFrame, pd.DataFrame]:
    """Generate evaluation summary, diagnostic plots, detail report, and test error table."""
    if model_name not in state.trained_models:
        raise ValueError(f"Model '{model_name}' has not been trained yet.")

    state.selected_model_name = model_name
    result = state.trained_models[model_name]

    metric_items = " | ".join(
        f"**{k}:** `{v:.4f}`" for k, v in result.metrics.items() if not np.isnan(v)
    )
    cv_text = (
        f" | **CV ({result.cv_metric_name}):** `{result.cv_mean:.4f} ± {result.cv_std:.4f}`"
        if result.cv_mean is not None
        else ""
    )
    summary_md = (
        f"### Evaluation: `{model_name}`\n"
        f"- {metric_items}{cv_text}\n"
        f"- **Training Time:** `{result.train_seconds:.3f}s`"
    )

    if state.detected_task_type == "classification":
        fig = _create_classification_diagnostics(state, result)
        labels = state.class_names or [str(i) for i in sorted(np.unique(state.y_test))]
        report_dict = classification_report(
            state.y_test,
            result.y_pred,
            target_names=labels,
            output_dict=True,
            zero_division=0,
        )
        report_df = pd.DataFrame(report_dict).T.reset_index().rename(columns={"index": "Class / Avg"})
        for col in ("precision", "recall", "f1-score"):
            if col in report_df.columns:
                report_df[col] = report_df[col].round(4)

        actual_labels = [labels[int(v)] for v in state.y_test]
        pred_labels = [labels[int(v)] for v in result.y_pred]
        error_df = state.X_test.copy()
        error_df.insert(0, "Actual", actual_labels)
        error_df.insert(1, "Predicted", pred_labels)
        error_df.insert(2, "Correct", [a == p for a, p in zip(actual_labels, pred_labels)])
        if result.y_proba is not None:
            error_df.insert(3, "Confidence", np.round(np.max(result.y_proba, axis=1), 4))
        # Put misclassified rows first for quick error analysis
        error_df = error_df.sort_values(by="Correct", ascending=True).head(30).reset_index(drop=True)
    else:
        fig = _create_regression_diagnostics(state, result)
        y_true = np.asarray(state.y_test, dtype=float)
        y_pred = np.asarray(result.y_pred, dtype=float)
        residuals = y_true - y_pred
        abs_err = np.abs(residuals)

        report_df = pd.DataFrame(
            [
                {"Statistic": "Mean Residual", "Value": round(float(np.mean(residuals)), 4)},
                {"Statistic": "Std Residual", "Value": round(float(np.std(residuals)), 4)},
                {"Statistic": "Median Abs Error", "Value": round(float(np.median(abs_err)), 4)},
                {"Statistic": "Max Abs Error", "Value": round(float(np.max(abs_err)), 4)},
                {"Statistic": "95th Pct Abs Error", "Value": round(float(np.percentile(abs_err, 95)), 4)},
            ]
        )

        error_df = state.X_test.copy()
        error_df.insert(0, "Actual", np.round(y_true, 4))
        error_df.insert(1, "Predicted", np.round(y_pred, 4))
        error_df.insert(2, "Abs Error", np.round(abs_err, 4))
        error_df = error_df.sort_values(by="Abs Error", ascending=False).head(30).reset_index(drop=True)

    return summary_md, fig, report_df, error_df


def create_pdp_figure(state: PipelineState, model_name: str) -> plt.Figure:
    """Create Partial Dependence Plots for up to 2 top numeric features."""
    if model_name not in state.trained_models or state.X_test is None:
        raise ValueError("Train a model before generating Partial Dependence Plots.")

    result = state.trained_models[model_name]
    num_cols = [c for c in state.numeric_features if c in state.X_test.columns and state.X_test[c].notna().sum() >= 5]
    fig, ax = plt.subplots(figsize=(10, 3.8))
    fig.patch.set_facecolor("#ffffff")

    if not num_cols:
        ax.text(0.5, 0.5, "No numeric features available for Partial Dependence.", ha="center", va="center")
        ax.set_axis_off()
        return fig

    features_to_plot = num_cols[:2]
    target_idx = 1 if (state.detected_task_type == "classification" and state.class_names and len(state.class_names) == 2) else 0
    try:
        PartialDependenceDisplay.from_estimator(
            result.pipeline,
            state.X_test.head(200),
            features=features_to_plot,
            target=target_idx if state.detected_task_type == "classification" else None,
            ax=ax,
        )
        ax.set_title(f"Partial Dependence ({model_name})", fontsize=11, fontweight="bold")
    except Exception as exc:
        ax.text(0.5, 0.5, f"PDP unavailable for this model/data:\n{exc}", ha="center", va="center")
        ax.set_axis_off()

    fig.tight_layout()
    return fig


def create_pr_threshold_analysis(
    state: PipelineState,
    model_name: str,
    threshold: float = 0.5,
) -> tuple[str, plt.Figure]:
    """Plot Precision-Recall & F1-vs-Threshold curves and report metrics at threshold."""
    from sklearn.metrics import average_precision_score, f1_score, precision_recall_curve, precision_score, recall_score

    if state.detected_task_type != "classification":
        raise ValueError("Threshold tuning is only applicable to classification tasks.")
    if model_name not in state.trained_models:
        raise ValueError(f"Model '{model_name}' has not been trained yet.")

    result = state.trained_models[model_name]
    if result.y_proba is None or result.y_proba.shape[1] != 2:
        raise ValueError("Threshold tuning requires binary classification with probability estimates.")

    y_true = np.asarray(state.y_test, dtype=int)
    y_scores = result.y_proba[:, 1]

    precision, recall, thresholds = precision_recall_curve(y_true, y_scores)
    ap = average_precision_score(y_true, y_scores)

    y_pred_thresh = (y_scores >= threshold).astype(int)
    p_at_t = precision_score(y_true, y_pred_thresh, zero_division=0)
    r_at_t = recall_score(y_true, y_pred_thresh, zero_division=0)
    f1_at_t = f1_score(y_true, y_pred_thresh, zero_division=0)

    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
    fig.patch.set_facecolor("#ffffff")

    axes[0].plot(recall, precision, color="#2563eb", lw=2, label=f"AP = {ap:.3f}")
    axes[0].scatter([r_at_t], [p_at_t], color="#dc2626", s=70, zorder=5, label=f"Threshold={threshold:.2f}")
    axes[0].set_xlabel("Recall")
    axes[0].set_ylabel("Precision")
    axes[0].set_title("Precision-Recall Curve", fontsize=10.5, fontweight="bold")
    axes[0].legend(fontsize=8.5)
    axes[0].grid(alpha=0.3)

    t_grid = np.linspace(0.05, 0.95, 37)
    f1_vals = [f1_score(y_true, (y_scores >= t).astype(int), zero_division=0) for t in t_grid]
    best_t = float(t_grid[int(np.argmax(f1_vals))])
    axes[1].plot(t_grid, f1_vals, color="#10b981", lw=2)
    axes[1].axvline(threshold, color="#dc2626", linestyle="--", label=f"Selected: {threshold:.2f}")
    axes[1].axvline(best_t, color="#6366f1", linestyle=":", label=f"Best F1: {best_t:.2f}")
    axes[1].set_xlabel("Decision Threshold")
    axes[1].set_ylabel("F1 Score")
    axes[1].set_title("F1 vs. Decision Threshold", fontsize=10.5, fontweight="bold")
    axes[1].legend(fontsize=8.5)
    axes[1].grid(alpha=0.3)

    fig.tight_layout()
    pos_label = state.class_names[1] if state.class_names and len(state.class_names) == 2 else "1"
    md = (
        f"### Threshold Analysis (`{model_name}`, Positive Class: `{pos_label}`)\n"
        f"- **Selected Threshold:** `{threshold:.2f}` (Optimal F1 threshold: `{best_t:.2f}`)\n"
        f"- **Precision:** `{p_at_t:.4f}` | **Recall:** `{r_at_t:.4f}` | **F1:** `{f1_at_t:.4f}` | **PR AUC:** `{ap:.4f}`"
    )
    return md, fig


def create_learning_curve_figure(state: PipelineState, model_name: str) -> plt.Figure:
    """Plot bias/variance learning curve (train vs. CV score across sample sizes)."""
    from sklearn.base import clone
    from sklearn.model_selection import learning_curve

    if model_name not in state.trained_models or state.X_train is None or state.y_train is None:
        raise ValueError("Train a model before generating a learning curve.")

    pipe = clone(state.trained_models[model_name].pipeline)
    scoring = "accuracy" if state.detected_task_type == "classification" else "r2"
    train_sizes, train_scores, val_scores = learning_curve(
        pipe,
        state.X_train,
        state.y_train,
        cv=3,
        train_sizes=np.linspace(0.2, 1.0, 5),
        scoring=scoring,
    )

    fig, ax = plt.subplots(figsize=(8, 4))
    fig.patch.set_facecolor("#ffffff")
    ax.plot(train_sizes, np.mean(train_scores, axis=1), "o-", color="#2563eb", label="Training Score")
    ax.plot(train_sizes, np.mean(val_scores, axis=1), "o-", color="#10b981", label="Validation Score")
    ax.set_title(f"Learning Curve ({model_name})", fontsize=11, fontweight="bold")
    ax.set_xlabel("Training Examples")
    ax.set_ylabel(scoring.upper())
    ax.legend(loc="best")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    return fig
