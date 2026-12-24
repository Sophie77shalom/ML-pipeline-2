"""Step-by-step End-to-End Machine Learning Pipeline built with Python and Gradio."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import gradio as gr
import matplotlib.pyplot as plt
import pandas as pd

from src.data_loader import (
    SAMPLE_DATASETS,
    create_eda_figure,
    infer_task_type,
    load_csv_file,
    load_sample_dataset,
    profile_dataframe,
)
from src.evaluator import create_pdp_figure, create_pr_threshold_analysis, evaluate_selected_model
from src.exporter import (
    bundle_to_sample_dataframe,
    compare_two_bundles,
    explain_single_prediction,
    export_model_bundle,
    generate_api_snippets,
    generate_docker_bundle,
    generate_model_card,
    load_model_bundle,
    predict_batch_csv,
    predict_single,
)
from src.preprocessor import prepare_data_and_preprocessor
from src.state import PipelineState, PreprocessConfig
from src.tracker import load_experiment_history, log_experiments
from src.trainer import (
    build_ensemble_model,
    calibrate_selected_model,
    default_selected_models,
    get_available_models,
    get_primary_metrics,
    train_and_compare_models,
    tune_top_model_with_optuna,
)

BASE_DIR = Path(__file__).resolve().parent
EXPORTS_DIR = BASE_DIR / "exports"
EXPERIMENTS_LOG = EXPORTS_DIR / "experiments.json"

CUSTOM_CSS = """
.pipeline-banner {
    background: linear-gradient(135deg, #f8fafc 0%, #eff6ff 100%);
    border: 1px solid #cbd5e1;
    border-radius: 10px;
    padding: 12px 16px;
    margin-bottom: 8px;
}
.step-card {
    border: 1px solid #e2e8f0;
    border-radius: 8px;
    padding: 10px;
}
"""


def _ensure_state(state: PipelineState | None) -> PipelineState:
    return state if isinstance(state, PipelineState) else PipelineState()


def _render_banner(state: PipelineState) -> str:
    s = state.step_statuses()
    badges = [
        f"{'✅' if s['data'] else '1️⃣'} **1. Data & EDA**",
        f"{'✅' if s['preprocess'] else '2️⃣'} **2. Preprocess & Split**",
        f"{'✅' if s['train'] else '3️⃣'} **3. Train & Compare**",
        f"{'✅' if s['evaluate'] else '4️⃣'} **4. Evaluate**",
        f"{'✅' if s['export'] else '5️⃣'} **5. Export & Predict**",
    ]
    dataset_info = f" | Active Dataset: `{state.dataset_name}`" if state.dataset_name else ""
    model_info = f" | Best/Selected Model: `{state.selected_model_name}`" if state.selected_model_name else ""
    return " &nbsp;→&nbsp; ".join(badges) + f"\n\n*Status:{dataset_info}{model_info or ' Ready to begin'}*"


def _reset_downstream_from_data(state: PipelineState) -> None:
    state.preprocess_config = None
    state.preprocessor = None
    state.X_train = None
    state.X_test = None
    state.y_train = None
    state.y_test = None
    state.label_encoder = None
    state.class_names = None
    state.transformed_feature_names = []
    state.numeric_features = []
    state.categorical_features = []
    state.trained_models = {}
    state.leaderboard_df = None
    state.selected_model_name = None
    state.exported_model_path = None


def _after_dataset_loaded(
    state: PipelineState,
    df: pd.DataFrame,
    default_target: str,
    dataset_name: str,
):
    plt.close("all")
    _reset_downstream_from_data(state)
    state.raw_df = df
    state.dataset_name = dataset_name
    state.target_column = default_target
    task_type = infer_task_type(df, default_target)
    state.detected_task_type = task_type

    summary_md, profile_df = profile_dataframe(df)
    eda_fig = create_eda_figure(df, default_target, task_type)
    cols = df.columns.tolist()
    feature_choices = [c for c in cols if c != default_target]

    avail_models = list(get_available_models(task_type).keys())
    def_models = [m for m in default_selected_models(task_type) if m in avail_models]
    metric_choices = get_primary_metrics(task_type)

    return (
        state,
        _render_banner(state),
        summary_md,
        df.head(20),
        profile_df,
        eda_fig,
        gr.update(choices=cols, value=default_target),
        gr.update(value=task_type),
        gr.update(choices=feature_choices, value=feature_choices),
        gr.update(value=task_type),
        gr.update(choices=avail_models, value=def_models),
        gr.update(choices=metric_choices, value=metric_choices[0]),
        f"*Dataset `{dataset_name}` loaded. Configure preprocessing options and click **Build Preprocessing & Split Data**.*",
        pd.DataFrame(),
    )


def on_load_sample(sample_label: str, state: PipelineState | None):
    state = _ensure_state(state)
    if not sample_label:
        raise gr.Error("Please select a sample dataset.")
    df, default_target = load_sample_dataset(sample_label)
    return _after_dataset_loaded(state, df, default_target, sample_label)


def on_upload_csv(csv_path: str | None, state: PipelineState | None):
    state = _ensure_state(state)
    if not csv_path:
        raise gr.Error("Please upload a CSV file first.")
    try:
        df, default_target = load_csv_file(csv_path)
    except Exception as exc:
        raise gr.Error(str(exc)) from exc
    return _after_dataset_loaded(state, df, default_target, Path(csv_path).name)


def on_target_or_task_change(target_col: str | None, task_override: str | None, state: PipelineState | None):
    state = _ensure_state(state)
    if state.raw_df is None or not target_col or target_col not in state.raw_df.columns:
        return (
            state,
            _render_banner(state),
            None,
            gr.update(),
            gr.update(),
            gr.update(),
            gr.update(),
            gr.update(),
        )
    plt.close("all")
    state.target_column = target_col
    task_type = task_override or infer_task_type(state.raw_df, target_col)
    state.detected_task_type = task_type
    eda_fig = create_eda_figure(state.raw_df, target_col, task_type)
    feature_choices = [c for c in state.raw_df.columns if c != target_col]
    avail_models = list(get_available_models(task_type).keys())
    def_models = [m for m in default_selected_models(task_type) if m in avail_models]
    metric_choices = get_primary_metrics(task_type)

    return (
        state,
        _render_banner(state),
        eda_fig,
        gr.update(choices=feature_choices, value=feature_choices),
        gr.update(value=task_type),
        gr.update(choices=avail_models, value=def_models),
        gr.update(choices=metric_choices, value=metric_choices[0]),
        gr.update(value=task_type),
    )


def on_target_selected(target_col: str | None, state: PipelineState | None):
    state = _ensure_state(state)
    if state.raw_df is None or not target_col:
        return on_target_or_task_change(target_col, None, state)
    inferred = infer_task_type(state.raw_df, target_col)
    return on_target_or_task_change(target_col, inferred, state)


def on_run_preprocessing(
    target_col: str | None,
    feature_cols: list[str] | None,
    task_type: str,
    test_size: float,
    random_state: int,
    stratify: bool,
    numeric_imputer: str,
    categorical_imputer: str,
    numeric_scaler: str,
    categorical_encoder: str,
    select_k_best: int,
    extract_datetime: bool,
    extract_text: bool,
    polynomial_features: bool,
    balance_classes: bool,
    chronological_split: bool,
    state: PipelineState | None,
):
    state = _ensure_state(state)
    if state.raw_df is None:
        raise gr.Error("Load a dataset in Step 1 before preprocessing.")
    resolved_target = target_col or state.target_column
    if not resolved_target:
        raise gr.Error("Select a target column first.")

    config = PreprocessConfig(
        target_column=resolved_target,
        feature_columns=list(feature_cols or []),
        task_type=task_type,
        test_size=float(test_size),
        random_state=int(random_state),
        stratify=bool(stratify),
        numeric_imputer=numeric_imputer,
        categorical_imputer=categorical_imputer,
        numeric_scaler=numeric_scaler,
        categorical_encoder=categorical_encoder,
        select_k_best=int(select_k_best or 0),
        extract_datetime_features=bool(extract_datetime),
        extract_text_features=bool(extract_text),
        polynomial_features=bool(polynomial_features),
        balance_classes=bool(balance_classes),
        chronological_split=bool(chronological_split),
    )
    try:
        summary_md, preview_df = prepare_data_and_preprocessor(state, config)
    except Exception as exc:
        raise gr.Error(str(exc)) from exc

    avail_models = list(get_available_models(task_type, seed=int(random_state)).keys())
    def_models = [m for m in default_selected_models(task_type) if m in avail_models]
    metric_choices = get_primary_metrics(task_type)

    return (
        state,
        _render_banner(state),
        summary_md,
        preview_df,
        gr.update(choices=avail_models, value=def_models),
        gr.update(choices=metric_choices, value=metric_choices[0]),
        gr.update(choices=[], value=None),
        gr.update(choices=[], value=None),
    )


def on_train_models(
    selected_models: list[str] | None,
    cv_folds: int,
    primary_metric: str,
    state: PipelineState | None,
    progress=gr.Progress(),
):
    state = _ensure_state(state)
    plt.close("all")
    progress(0.2, desc="Training & cross-validating selected models...")
    try:
        leaderboard_df, lb_fig, trained_names, summary_md = train_and_compare_models(
            state=state,
            selected_model_names=list(selected_models or []),
            cv_folds=int(cv_folds),
            primary_metric=primary_metric,
        )
        progress(0.85, desc="Generating evaluation diagnostics...")
        best_name = trained_names[0]
        eval_md, eval_fig, report_df, error_df = evaluate_selected_model(state, best_name)
        history_df = log_experiments(state, EXPERIMENTS_LOG)
    except Exception as exc:
        raise gr.Error(str(exc)) from exc

    return (
        state,
        _render_banner(state),
        summary_md,
        leaderboard_df,
        lb_fig,
        history_df,
        gr.update(choices=trained_names, value=best_name),
        gr.update(choices=trained_names, value=best_name),
        eval_md,
        eval_fig,
        report_df,
        error_df,
    )


def on_tune_top_model(cv_folds: int, primary_metric: str, n_trials: int, state: PipelineState | None):
    state = _ensure_state(state)
    if not state.trained_models or not state.selected_model_name:
        raise gr.Error("Train at least one model in Step 3 before tuning.")
    plt.close("all")
    try:
        lb_df, lb_fig, trained_names, summary_md = tune_top_model_with_optuna(
            state=state,
            base_model_name=state.selected_model_name,
            cv_folds=int(cv_folds),
            primary_metric=primary_metric,
            n_trials=int(n_trials),
        )
        best_name = trained_names[0]
        eval_md, eval_fig, report_df, error_df = evaluate_selected_model(state, best_name)
        history_df = log_experiments(state, EXPERIMENTS_LOG)
    except Exception as exc:
        raise gr.Error(str(exc)) from exc

    return (
        state,
        _render_banner(state),
        summary_md,
        lb_df,
        lb_fig,
        history_df,
        gr.update(choices=trained_names, value=best_name),
        gr.update(choices=trained_names, value=best_name),
        eval_md,
        eval_fig,
        report_df,
        error_df,
    )


def on_build_ensemble(strategy: str, primary_metric: str, state: PipelineState | None):
    state = _ensure_state(state)
    plt.close("all")
    try:
        lb_df, lb_fig, trained_names, summary_md = build_ensemble_model(
            state=state,
            primary_metric=primary_metric,
            strategy=strategy,
        )
        best_name = trained_names[0]
        eval_md, eval_fig, report_df, error_df = evaluate_selected_model(state, best_name)
        history_df = log_experiments(state, EXPERIMENTS_LOG)
    except Exception as exc:
        raise gr.Error(str(exc)) from exc

    return (
        state,
        _render_banner(state),
        summary_md,
        lb_df,
        lb_fig,
        history_df,
        gr.update(choices=trained_names, value=best_name),
        gr.update(choices=trained_names, value=best_name),
        eval_md,
        eval_fig,
        report_df,
        error_df,
    )


def on_generate_pdp(model_name: str | None, state: PipelineState | None):
    state = _ensure_state(state)
    chosen = model_name or state.selected_model_name
    if not chosen:
        raise gr.Error("Train a model in Step 3 first.")
    plt.close("all")
    try:
        return create_pdp_figure(state, chosen)
    except Exception as exc:
        raise gr.Error(str(exc)) from exc


def on_calibrate_model(primary_metric: str, state: PipelineState | None):
    state = _ensure_state(state)
    if not state.selected_model_name:
        raise gr.Error("Train a model in Step 3 first.")
    plt.close("all")
    try:
        lb_df, lb_fig, trained_names, summary_md = calibrate_selected_model(
            state=state,
            model_name=state.selected_model_name,
            primary_metric=primary_metric,
        )
        best_name = trained_names[0]
        eval_md, eval_fig, report_df, error_df = evaluate_selected_model(state, best_name)
        history_df = log_experiments(state, EXPERIMENTS_LOG)
    except Exception as exc:
        raise gr.Error(str(exc)) from exc
    return (
        state,
        _render_banner(state),
        summary_md,
        lb_df,
        lb_fig,
        history_df,
        gr.update(choices=trained_names, value=best_name),
        gr.update(choices=trained_names, value=best_name),
        eval_md,
        eval_fig,
        report_df,
        error_df,
    )


def on_pr_threshold(model_name: str | None, threshold: float, state: PipelineState | None):
    state = _ensure_state(state)
    chosen = model_name or state.selected_model_name
    if not chosen:
        raise gr.Error("Train a model in Step 3 first.")
    plt.close("all")
    try:
        return create_pr_threshold_analysis(state, chosen, float(threshold))
    except Exception as exc:
        raise gr.Error(str(exc)) from exc


def on_evaluate_model(model_name: str | None, state: PipelineState | None):
    state = _ensure_state(state)
    if not model_name:
        raise gr.Error("Train models in Step 3 first.")
    plt.close("all")
    try:
        eval_md, eval_fig, report_df, error_df = evaluate_selected_model(state, model_name)
    except Exception as exc:
        raise gr.Error(str(exc)) from exc

    return (
        state,
        _render_banner(state),
        eval_md,
        eval_fig,
        report_df,
        error_df,
        gr.update(value=model_name),
    )


def _bundle_summary_md(bundle: dict[str, Any], source_label: str) -> str:
    metrics_str = " | ".join(
        f"{k}: `{v:.4f}`" for k, v in bundle.get("metrics", {}).items() if pd.notna(v)
    )
    return (
        f"### Active Inference Bundle ({source_label})\n"
        f"- **Model:** `{bundle.get('model_name', 'Pipeline')}` | **Task:** `{bundle['task_type'].title()}`\n"
        f"- **Target:** `{bundle['target_column']}` | **Features:** `{len(bundle['feature_columns'])}`\n"
        + (f"- **Test Metrics:** {metrics_str}" if metrics_str else "")
    )


def on_export_model(model_name: str | None, state: PipelineState | None):
    state = _ensure_state(state)
    chosen = model_name or state.selected_model_name
    if not chosen:
        raise gr.Error("No trained model selected. Complete Step 3 first.")
    try:
        export_path, bundle = export_model_bundle(state, chosen, EXPORTS_DIR)
    except Exception as exc:
        raise gr.Error(str(exc)) from exc

    sample_df = bundle_to_sample_dataframe(bundle)
    return (
        state,
        bundle,
        _render_banner(state),
        _bundle_summary_md(bundle, "Exported from Session"),
        export_path,
        sample_df,
        "",
        generate_api_snippets(bundle),
    )


def on_load_bundle(bundle_file: str | None, state: PipelineState | None):
    state = _ensure_state(state)
    if not bundle_file:
        raise gr.Error("Upload a .joblib bundle file first.")
    try:
        bundle = load_model_bundle(bundle_file)
    except Exception as exc:
        raise gr.Error(str(exc)) from exc

    sample_df = bundle_to_sample_dataframe(bundle)
    return (
        bundle,
        _render_banner(state),
        _bundle_summary_md(bundle, Path(bundle_file).name),
        sample_df,
        "",
        generate_api_snippets(bundle),
    )


def on_predict_single(
    row_df: pd.DataFrame | None,
    json_override: str,
    bundle: dict[str, Any] | None,
):
    if bundle is None:
        raise gr.Error("Export a trained model or load a .joblib bundle first.")
    try:
        pred_md, proba_df = predict_single(bundle, row_df, json_override)
        explain_df = explain_single_prediction(bundle, row_df, json_override)
    except Exception as exc:
        raise gr.Error(str(exc)) from exc
    return pred_md, proba_df, explain_df


def on_generate_docker(state: PipelineState | None):
    state = _ensure_state(state)
    if not state.exported_model_path:
        raise gr.Error("Export a .joblib model bundle first.")
    return generate_docker_bundle(state.exported_model_path, EXPORTS_DIR)


def on_generate_model_card(bundle: dict[str, Any] | None):
    if bundle is None:
        raise gr.Error("Export or load a .joblib model bundle first.")
    return generate_model_card(bundle, EXPORTS_DIR)


def on_apply_preset(preset_name: str):
    if preset_name == "Fast Baseline":
        return 0.20, 3, 5
    if preset_name == "Max Accuracy":
        return 0.15, 5, 20
    return 0.20, 5, 10


def on_compare_bundles(champ_file: str | None, chall_file: str | None, csv_file: str | None):
    if not champ_file or not chall_file or not csv_file:
        raise gr.Error("Upload Champion .joblib, Challenger .joblib, and a CSV file.")
    try:
        return compare_two_bundles(champ_file, chall_file, csv_file)
    except Exception as exc:
        raise gr.Error(str(exc)) from exc


def on_predict_batch(csv_path: str | None, bundle: dict[str, Any] | None):
    if bundle is None:
        raise gr.Error("Export a trained model or load a .joblib bundle first.")
    if not csv_path:
        raise gr.Error("Upload a CSV file to score.")
    try:
        summary_md, preview_df, out_path = predict_batch_csv(bundle, csv_path, EXPORTS_DIR)
    except Exception as exc:
        raise gr.Error(str(exc)) from exc
    return summary_md, preview_df, out_path


def build_app() -> gr.Blocks:
    """Construct the complete 5-step Gradio ML pipeline interface."""
    with gr.Blocks(title="End-to-End ML Pipeline Studio") as demo:
        pipeline_state = gr.State(None)
        bundle_state = gr.State(None)

        gr.Markdown(
            "# End-to-End Machine Learning Pipeline Studio\n"
            "Walk through every stage of a tabular ML workflow sequentially: **Data & EDA → Preprocessing → Training → Evaluation → Export & Inference**."
        )
        banner_md = gr.Markdown(
            value=_render_banner(PipelineState()),
            elem_classes=["pipeline-banner"],
        )

        with gr.Tabs(selected="step1") as tabs:
            # -----------------------------------------------------------------
            # STEP 1: DATA & EDA
            # -----------------------------------------------------------------
            with gr.Tab("1. Data & EDA", id="step1"):
                with gr.Row():
                    with gr.Column(scale=1):
                        gr.Markdown("### Load Dataset")
                        sample_dropdown = gr.Dropdown(
                            label="Built-in Sample Datasets",
                            choices=list(SAMPLE_DATASETS.keys()),
                            value="Customer Churn (Mixed Classification)",
                        )
                        load_sample_btn = gr.Button("Load Sample Dataset", variant="primary")

                        gr.Markdown("---\n**Or upload your own CSV / Parquet / Excel:**")
                        csv_upload = gr.File(
                            label="Upload Data File (.csv, .parquet, .xlsx)",
                            file_types=[".csv", ".parquet", ".xlsx", ".xls"],
                            type="filepath",
                        )
                        load_csv_btn = gr.Button("Load Uploaded File")

                        gr.Markdown("---\n### Target & Task")
                        target_dropdown = gr.Dropdown(label="Target Column", choices=[], value=None)
                        task_radio = gr.Radio(
                            label="Task Type (Auto-detected, override if needed)",
                            choices=["classification", "regression"],
                            value="classification",
                        )

                    with gr.Column(scale=2):
                        data_summary_md = gr.Markdown("Load a dataset on the left to inspect its schema, missing values, and distributions.")
                        eda_plot = gr.Plot(label="Exploratory Data Analysis")

                with gr.Row():
                    preview_df_comp = gr.Dataframe(label="Data Preview (First 20 Rows)", interactive=False, wrap=True)
                with gr.Row():
                    profile_df_comp = gr.Dataframe(label="Column Profile", interactive=False, wrap=True)

                with gr.Row():
                    to_step2_btn = gr.Button("Proceed to Step 2: Preprocessing →", variant="primary")

            # -----------------------------------------------------------------
            # STEP 2: PREPROCESSING & SPLIT
            # -----------------------------------------------------------------
            with gr.Tab("2. Preprocessing", id="step2"):
                with gr.Row():
                    with gr.Column(scale=1):
                        gr.Markdown("### Split & Feature Selection")
                        step2_task_radio = gr.Radio(
                            label="Task Type",
                            choices=["classification", "regression"],
                            value="classification",
                        )
                        feature_checkboxes = gr.CheckboxGroup(label="Feature Columns", choices=[], value=[])
                        test_size_slider = gr.Slider(
                            label="Test Split Ratio",
                            minimum=0.10,
                            maximum=0.40,
                            step=0.05,
                            value=0.20,
                        )
                        seed_number = gr.Number(label="Random Seed", value=42, precision=0)
                        stratify_checkbox = gr.Checkbox(
                            label="Stratified Split (classification)",
                            value=True,
                        )
                        chronological_checkbox = gr.Checkbox(
                            label="Chronological / Time-Series Split (no shuffle + TimeSeriesSplit CV)",
                            value=False,
                        )

                    with gr.Column(scale=1):
                        gr.Markdown("### Transformations (`ColumnTransformer`)")
                        num_imputer_dd = gr.Dropdown(
                            label="Numeric Imputation",
                            choices=["median", "mean", "most_frequent"],
                            value="median",
                        )
                        cat_imputer_dd = gr.Dropdown(
                            label="Categorical Imputation",
                            choices=["most_frequent", "constant"],
                            value="most_frequent",
                        )
                        num_scaler_dd = gr.Dropdown(
                            label="Numeric Scaling",
                            choices=["standard", "minmax", "robust", "none"],
                            value="standard",
                        )
                        cat_encoder_dd = gr.Dropdown(
                            label="Categorical Encoding",
                            choices=["onehot", "ordinal"],
                            value="onehot",
                        )
                        select_k_number = gr.Number(
                            label="SelectKBest Features (0 = keep all)",
                            value=0,
                            precision=0,
                            minimum=0,
                        )
                        extract_dt_checkbox = gr.Checkbox(
                            label="Auto-extract Date/Time Features (year, month, day, dayofweek)",
                            value=True,
                        )
                        extract_text_checkbox = gr.Checkbox(
                            label="Auto-extract Text Features (TF-IDF on free-text columns)",
                            value=True,
                        )
                        poly_checkbox = gr.Checkbox(
                            label="Polynomial Interaction Features (degree=2 on numeric)",
                            value=False,
                        )
                        balance_checkbox = gr.Checkbox(
                            label="Handle Imbalanced Classes (class_weight='balanced')",
                            value=False,
                        )
                        run_prep_btn = gr.Button("Build Preprocessing & Split Data", variant="primary")

                prep_summary_md = gr.Markdown("*Configure options above and click **Build Preprocessing & Split Data**.*")
                prep_preview_df = gr.Dataframe(
                    label="Transformed Training Features Preview (First 10 Rows)",
                    interactive=False,
                    wrap=True,
                )
                with gr.Row():
                    to_step3_btn = gr.Button("Proceed to Step 3: Model Training →", variant="primary")

            # -----------------------------------------------------------------
            # STEP 3: MODEL TRAINING & LEADERBOARD
            # -----------------------------------------------------------------
            with gr.Tab("3. Model Training", id="step3"):
                with gr.Row():
                    with gr.Column(scale=1):
                        gr.Markdown("### Quick-Run Preset")
                        with gr.Row():
                            preset_dd = gr.Dropdown(
                                label="Preset Profile",
                                choices=["Fast Baseline", "Balanced AutoML", "Max Accuracy"],
                                value="Balanced AutoML",
                            )
                            apply_preset_btn = gr.Button("Apply Preset")
                        gr.Markdown("### Select Candidate Models")
                        model_checkboxes = gr.CheckboxGroup(
                            label="Models to Train & Compare",
                            choices=list(get_available_models("classification").keys()),
                            value=default_selected_models("classification"),
                        )
                        cv_slider = gr.Slider(
                            label="Cross-Validation Folds (0 = skip CV)",
                            minimum=0,
                            maximum=10,
                            step=1,
                            value=5,
                        )
                        primary_metric_dd = gr.Dropdown(
                            label="Primary Ranking Metric",
                            choices=get_primary_metrics("classification"),
                            value="F1 (weighted)",
                        )
                        train_btn = gr.Button("Train & Compare Models", variant="primary")

                        gr.Markdown("---\n### Advanced Optimization")
                        optuna_trials_slider = gr.Slider(
                            label="Optuna Tuning Trials",
                            minimum=5,
                            maximum=30,
                            step=5,
                            value=10,
                        )
                        tune_btn = gr.Button("Auto-Tune Top Model (Optuna)")
                        with gr.Row():
                            vote_btn = gr.Button("Build Voting Ensemble")
                            stack_btn = gr.Button("Build Stacking Ensemble")
                        calibrate_btn = gr.Button("Calibrate Top Classifier (Sigmoid)")

                    with gr.Column(scale=2):
                        train_summary_md = gr.Markdown("*Select models and click **Train & Compare Models**.*")
                        leaderboard_df_comp = gr.Dataframe(label="Model Leaderboard", interactive=False, wrap=True)
                        leaderboard_plot = gr.Plot(label="Model Comparison Chart")
                        history_df_comp = gr.Dataframe(
                            label="Experiment History (Saved Across Runs)",
                            value=load_experiment_history(EXPERIMENTS_LOG),
                            interactive=False,
                            wrap=True,
                        )

                with gr.Row():
                    to_step4_btn = gr.Button("Proceed to Step 4: Evaluation & Diagnostics →", variant="primary")

            # -----------------------------------------------------------------
            # STEP 4: EVALUATION & DIAGNOSTICS
            # -----------------------------------------------------------------
            with gr.Tab("4. Evaluation", id="step4"):
                with gr.Row():
                    eval_model_dd = gr.Dropdown(label="Select Trained Model to Inspect", choices=[], value=None)
                    eval_refresh_btn = gr.Button("Inspect Model", variant="primary")
                    pdp_btn = gr.Button("Generate Partial Dependence Plot (PDP)")

                eval_summary_md = gr.Markdown("*Train models in Step 3 to unlock evaluation diagnostics.*")
                eval_plot = gr.Plot(label="Diagnostic Plots")
                pdp_plot = gr.Plot(label="Partial Dependence Plot (Top Numeric Features)")
                with gr.Row():
                    threshold_slider = gr.Slider(
                        label="Binary Classification Decision Threshold",
                        minimum=0.05,
                        maximum=0.95,
                        step=0.05,
                        value=0.50,
                    )
                    pr_btn = gr.Button("Analyze Threshold & PR Curve")
                pr_summary_md = gr.Markdown()
                pr_plot = gr.Plot(label="Precision-Recall & F1 vs. Threshold")
                with gr.Row():
                    eval_report_df = gr.Dataframe(label="Detailed Metrics / Residual Summary", interactive=False, wrap=True)
                with gr.Row():
                    eval_errors_df = gr.Dataframe(
                        label="Error Analysis (Worst / Misclassified Test Samples First)",
                        interactive=False,
                        wrap=True,
                    )
                with gr.Row():
                    to_step5_btn = gr.Button("Proceed to Step 5: Export & Live Inference →", variant="primary")

            # -----------------------------------------------------------------
            # STEP 5: EXPORT & LIVE INFERENCE
            # -----------------------------------------------------------------
            with gr.Tab("5. Export & Inference", id="step5"):
                with gr.Row():
                    with gr.Column(scale=1):
                        gr.Markdown("### Export Trained Pipeline")
                        export_model_dd = gr.Dropdown(label="Model to Export", choices=[], value=None)
                        export_btn = gr.Button("Export Model Bundle (.joblib)", variant="primary")
                        export_file = gr.File(label="Download Exported .joblib Bundle", interactive=False)
                        docker_btn = gr.Button("Generate Dockerfile (FastAPI Serving)")
                        docker_file = gr.File(label="Download Dockerfile", interactive=False)
                        card_btn = gr.Button("Generate Model Card (model_card.md)")
                        card_file = gr.File(label="Download Model Card", interactive=False)

                        gr.Markdown("---\n### Or Load Existing Bundle")
                        bundle_upload = gr.File(label="Upload .joblib Bundle", file_types=[".joblib"], type="filepath")
                        load_bundle_btn = gr.Button("Load Uploaded Bundle")

                    with gr.Column(scale=2):
                        bundle_summary_md = gr.Markdown("*Export a trained model or upload an existing `.joblib` bundle to run predictions.*")

                        with gr.Tabs():
                            with gr.Tab("Single-Row Prediction"):
                                gr.Markdown("Edit the feature row below **or** provide a JSON object override:")
                                single_input_df = gr.Dataframe(
                                    label="Feature Input Row (Editable)",
                                    interactive=True,
                                    wrap=True,
                                )
                                single_json_tb = gr.Textbox(
                                    label="Sample / Override JSON (Optional — leave empty to score the table row above)",
                                    lines=6,
                                    placeholder='{"feature_1": 1.0, ...}',
                                )
                                predict_single_btn = gr.Button("Run Single Prediction", variant="primary")
                                single_pred_md = gr.Markdown()
                                single_proba_df = gr.Dataframe(label="Prediction Details", interactive=False)
                                single_explain_df = gr.Dataframe(
                                    label="Per-Row Feature Contributions (vs. Baseline)",
                                    interactive=False,
                                    wrap=True,
                                )

                            with gr.Tab("Batch CSV Scoring"):
                                batch_csv_upload = gr.File(
                                    label="Upload CSV with Feature Columns",
                                    file_types=[".csv"],
                                    type="filepath",
                                )
                                predict_batch_btn = gr.Button("Run Batch Predictions", variant="primary")
                                batch_summary_md = gr.Markdown()
                                batch_preview_df = gr.Dataframe(label="Scored Output Preview (First 25 Rows)", interactive=False, wrap=True)
                                batch_output_file = gr.File(label="Download Predictions CSV", interactive=False)

                            with gr.Tab("Champion vs. Challenger"):
                                champ_upload = gr.File(label="Champion Bundle (.joblib)", file_types=[".joblib"], type="filepath")
                                chall_upload = gr.File(label="Challenger Bundle (.joblib)", file_types=[".joblib"], type="filepath")
                                compare_csv_upload = gr.File(label="Comparison CSV", file_types=[".csv"], type="filepath")
                                compare_btn = gr.Button("Compare Models Side-by-Side", variant="primary")
                                compare_summary_md = gr.Markdown()
                                compare_preview_df = gr.Dataframe(label="Side-by-Side Predictions (First 25 Rows)", interactive=False, wrap=True)

                            with gr.Tab("API Client Snippets"):
                                api_snippets_md = gr.Markdown("*Export or load a `.joblib` bundle to generate `curl` and Python `requests` snippets.*")

        # ---------------------------------------------------------------------
        # EVENT WIRING
        # ---------------------------------------------------------------------
        step1_outputs = [
            pipeline_state,
            banner_md,
            data_summary_md,
            preview_df_comp,
            profile_df_comp,
            eda_plot,
            target_dropdown,
            task_radio,
            feature_checkboxes,
            step2_task_radio,
            model_checkboxes,
            primary_metric_dd,
            prep_summary_md,
            prep_preview_df,
        ]

        load_sample_btn.click(
            fn=on_load_sample,
            inputs=[sample_dropdown, pipeline_state],
            outputs=step1_outputs,
        )
        load_csv_btn.click(
            fn=on_upload_csv,
            inputs=[csv_upload, pipeline_state],
            outputs=step1_outputs,
        )

        target_dropdown.change(
            fn=on_target_selected,
            inputs=[target_dropdown, pipeline_state],
            outputs=[
                pipeline_state,
                banner_md,
                eda_plot,
                feature_checkboxes,
                step2_task_radio,
                model_checkboxes,
                primary_metric_dd,
                task_radio,
            ],
        )

        task_radio.change(
            fn=on_target_or_task_change,
            inputs=[target_dropdown, task_radio, pipeline_state],
            outputs=[
                pipeline_state,
                banner_md,
                eda_plot,
                feature_checkboxes,
                step2_task_radio,
                model_checkboxes,
                primary_metric_dd,
                task_radio,
            ],
        )

        run_prep_btn.click(
            fn=on_run_preprocessing,
            inputs=[
                target_dropdown,
                feature_checkboxes,
                step2_task_radio,
                test_size_slider,
                seed_number,
                stratify_checkbox,
                num_imputer_dd,
                cat_imputer_dd,
                num_scaler_dd,
                cat_encoder_dd,
                select_k_number,
                extract_dt_checkbox,
                extract_text_checkbox,
                poly_checkbox,
                balance_checkbox,
                chronological_checkbox,
                pipeline_state,
            ],
            outputs=[
                pipeline_state,
                banner_md,
                prep_summary_md,
                prep_preview_df,
                model_checkboxes,
                primary_metric_dd,
                eval_model_dd,
                export_model_dd,
            ],
        )

        train_outputs = [
            pipeline_state,
            banner_md,
            train_summary_md,
            leaderboard_df_comp,
            leaderboard_plot,
            history_df_comp,
            eval_model_dd,
            export_model_dd,
            eval_summary_md,
            eval_plot,
            eval_report_df,
            eval_errors_df,
        ]

        train_btn.click(
            fn=on_train_models,
            inputs=[model_checkboxes, cv_slider, primary_metric_dd, pipeline_state],
            outputs=train_outputs,
        )
        tune_btn.click(
            fn=on_tune_top_model,
            inputs=[cv_slider, primary_metric_dd, optuna_trials_slider, pipeline_state],
            outputs=train_outputs,
        )
        vote_btn.click(
            fn=lambda m, s: on_build_ensemble("voting", m, s),
            inputs=[primary_metric_dd, pipeline_state],
            outputs=train_outputs,
        )
        stack_btn.click(
            fn=lambda m, s: on_build_ensemble("stacking", m, s),
            inputs=[primary_metric_dd, pipeline_state],
            outputs=train_outputs,
        )
        pdp_btn.click(
            fn=on_generate_pdp,
            inputs=[eval_model_dd, pipeline_state],
            outputs=pdp_plot,
        )
        calibrate_btn.click(
            fn=on_calibrate_model,
            inputs=[primary_metric_dd, pipeline_state],
            outputs=train_outputs,
        )
        pr_btn.click(
            fn=on_pr_threshold,
            inputs=[eval_model_dd, threshold_slider, pipeline_state],
            outputs=[pr_summary_md, pr_plot],
        )
        docker_btn.click(
            fn=on_generate_docker,
            inputs=[pipeline_state],
            outputs=docker_file,
        )
        card_btn.click(
            fn=on_generate_model_card,
            inputs=[bundle_state],
            outputs=card_file,
        )
        apply_preset_btn.click(
            fn=on_apply_preset,
            inputs=[preset_dd],
            outputs=[test_size_slider, cv_slider, optuna_trials_slider],
        )

        eval_refresh_btn.click(
            fn=on_evaluate_model,
            inputs=[eval_model_dd, pipeline_state],
            outputs=[
                pipeline_state,
                banner_md,
                eval_summary_md,
                eval_plot,
                eval_report_df,
                eval_errors_df,
                export_model_dd,
            ],
        )

        export_btn.click(
            fn=on_export_model,
            inputs=[export_model_dd, pipeline_state],
            outputs=[
                pipeline_state,
                bundle_state,
                banner_md,
                bundle_summary_md,
                export_file,
                single_input_df,
                single_json_tb,
                api_snippets_md,
            ],
        )

        load_bundle_btn.click(
            fn=on_load_bundle,
            inputs=[bundle_upload, pipeline_state],
            outputs=[
                bundle_state,
                banner_md,
                bundle_summary_md,
                single_input_df,
                single_json_tb,
                api_snippets_md,
            ],
        )

        predict_single_btn.click(
            fn=on_predict_single,
            inputs=[single_input_df, single_json_tb, bundle_state],
            outputs=[single_pred_md, single_proba_df, single_explain_df],
        )

        predict_batch_btn.click(
            fn=on_predict_batch,
            inputs=[batch_csv_upload, bundle_state],
            outputs=[batch_summary_md, batch_preview_df, batch_output_file],
        )
        compare_btn.click(
            fn=on_compare_bundles,
            inputs=[champ_upload, chall_upload, compare_csv_upload],
            outputs=[compare_summary_md, compare_preview_df],
        )

        # Tab navigation buttons
        to_step2_btn.click(fn=lambda: gr.update(selected="step2"), outputs=tabs)
        to_step3_btn.click(fn=lambda: gr.update(selected="step3"), outputs=tabs)
        to_step4_btn.click(fn=lambda: gr.update(selected="step4"), outputs=tabs)
        to_step5_btn.click(fn=lambda: gr.update(selected="step5"), outputs=tabs)

    return demo


if __name__ == "__main__":
    import os

    app = build_app()
    auth_env = os.environ.get("GRADIO_AUTH", "").strip()
    auth_tuple = tuple(auth_env.split(":", 1)) if ":" in auth_env else None
    app.launch(
        theme=gr.themes.Soft(),
        css=CUSTOM_CSS,
        inbrowser=True,
        auth=auth_tuple,
    )
