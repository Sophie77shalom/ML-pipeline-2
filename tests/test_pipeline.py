"""End-to-end test suite for the Machine Learning Pipeline Studio."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import app as grad_app
from src.data_loader import (
    SAMPLE_DATASETS,
    create_eda_figure,
    infer_task_type,
    load_csv_file,
    load_sample_dataset,
    profile_dataframe,
)
from src.evaluator import evaluate_selected_model
from src.exporter import (
    bundle_to_sample_dataframe,
    bundle_to_sample_json,
    export_model_bundle,
    load_model_bundle,
    predict_batch_csv,
    predict_single,
)
from src.preprocessor import prepare_data_and_preprocessor
from src.state import PipelineState, PreprocessConfig
from src.trainer import train_and_compare_models


def test_full_classification_pipeline_end_to_end(tmp_path: Path):
    """Run all 5 steps on mixed classification data with missing values."""
    state = PipelineState()
    df, target = load_sample_dataset("Customer Churn (Mixed Classification)")
    state.dataset_name = "Customer Churn (Mixed Classification)"
    state.raw_df = df
    state.target_column = target
    state.detected_task_type = infer_task_type(df, target)

    assert state.detected_task_type == "classification"
    summary_md, profile_df = profile_dataframe(df)
    assert "Dataset Overview" in summary_md
    assert len(profile_df) == df.shape[1]

    eda_fig = create_eda_figure(df, target, state.detected_task_type)
    assert eda_fig is not None
    plt.close(eda_fig)

    feature_cols = [c for c in df.columns if c != target]
    cfg = PreprocessConfig(
        target_column=target,
        feature_columns=feature_cols,
        task_type="classification",
        test_size=0.2,
        random_state=42,
        stratify=True,
        numeric_imputer="median",
        categorical_imputer="most_frequent",
        numeric_scaler="standard",
        categorical_encoder="onehot",
        select_k_best=0,
    )
    prep_md, preview_df = prepare_data_and_preprocessor(state, cfg)
    assert "Preprocessing & Split Complete" in prep_md
    assert not preview_df.empty
    assert len(state.X_train) + len(state.X_test) == len(df)

    lb_df, lb_fig, trained_names, train_md = train_and_compare_models(
        state=state,
        selected_model_names=["Logistic Regression", "Random Forest"],
        cv_folds=3,
        primary_metric="F1 (weighted)",
    )
    assert len(lb_df) == 2
    assert len(trained_names) == 2
    assert "Training Complete" in train_md
    plt.close(lb_fig)

    eval_md, eval_fig, report_df, error_df = evaluate_selected_model(state, trained_names[0])
    assert trained_names[0] in eval_md
    assert not report_df.empty
    assert not error_df.empty
    plt.close(eval_fig)

    bundle_path, bundle = export_model_bundle(state, trained_names[0], tmp_path / "exports")
    assert Path(bundle_path).exists()
    reloaded = load_model_bundle(bundle_path)
    assert reloaded["target_column"] == target

    sample_df = bundle_to_sample_dataframe(reloaded)
    pred_md, proba_df = predict_single(reloaded, sample_df, "")
    assert "Predicted" in pred_md
    assert not proba_df.empty

    # JSON override prediction
    sample_json = json.loads(bundle_to_sample_json(reloaded))
    pred_md_json, _ = predict_single(reloaded, None, json.dumps(sample_json))
    assert "Predicted" in pred_md_json

    # Batch CSV scoring
    batch_in = tmp_path / "batch_in.csv"
    state.X_test.head(15).to_csv(batch_in, index=False)
    batch_md, batch_preview, batch_out = predict_batch_csv(reloaded, str(batch_in), tmp_path / "exports")
    assert "Batch Scoring Complete" in batch_md
    assert len(batch_preview) == 15
    assert Path(batch_out).exists()
    scored_df = pd.read_csv(batch_out)
    assert f"predicted_{target}" in scored_df.columns
    assert len(scored_df) == 15


def test_full_regression_pipeline_with_select_k_best(tmp_path: Path):
    """Run all 5 steps on mixed regression data with SelectKBest enabled."""
    state = PipelineState()
    df, target = load_sample_dataset("House Prices (Mixed Regression)")
    state.dataset_name = "House Prices (Mixed Regression)"
    state.raw_df = df
    state.target_column = target
    state.detected_task_type = infer_task_type(df, target)
    assert state.detected_task_type == "regression"

    feature_cols = [c for c in df.columns if c != target]
    cfg = PreprocessConfig(
        target_column=target,
        feature_columns=feature_cols,
        task_type="regression",
        test_size=0.2,
        random_state=7,
        numeric_imputer="mean",
        categorical_imputer="constant",
        numeric_scaler="robust",
        categorical_encoder="ordinal",
        select_k_best=4,
    )
    _, preview_df = prepare_data_and_preprocessor(state, cfg)
    assert preview_df.shape[1] == 4

    lb_df, lb_fig, trained_names, _ = train_and_compare_models(
        state=state,
        selected_model_names=["Ridge Regression", "Random Forest Regressor"],
        cv_folds=3,
        primary_metric="R2",
    )
    assert len(lb_df) == 2
    assert lb_df.iloc[0]["R2"] > 0.7
    plt.close(lb_fig)

    eval_md, eval_fig, report_df, error_df = evaluate_selected_model(state, trained_names[0])
    assert "Evaluation" in eval_md
    assert "Mean Residual" in report_df["Statistic"].tolist()
    assert not error_df.empty
    plt.close(eval_fig)

    bundle_path, _ = export_model_bundle(state, trained_names[0], tmp_path)
    reloaded = load_model_bundle(bundle_path)
    sample_df = bundle_to_sample_dataframe(reloaded)
    pred_md, details_df = predict_single(reloaded, sample_df, "")
    assert "Predicted" in pred_md
    assert len(details_df) == 1


def test_csv_loader_and_all_sample_datasets(tmp_path: Path):
    """Verify every built-in sample dataset loads and custom CSV loading works."""
    for label in SAMPLE_DATASETS:
        df, target = load_sample_dataset(label)
        assert target in df.columns
        assert len(df) >= 100

    csv_path = tmp_path / "custom.csv"
    df, target = load_sample_dataset("Iris (Classification)")
    df.to_csv(csv_path, index=False)
    loaded_df, default_target = load_csv_file(str(csv_path))
    assert loaded_df.shape == df.shape
    assert default_target == df.columns[-1]


def test_gradio_app_constructs_and_callbacks_work(tmp_path: Path):
    """Verify Gradio Blocks app builds cleanly and handler chain executes without errors."""
    demo = grad_app.build_app()
    assert demo is not None

    res1 = grad_app.on_load_sample("Iris (Classification)", None)
    state = res1[0]
    assert state.step_statuses()["data"] is True

    feature_cols = [c for c in state.raw_df.columns if c != state.target_column]
    res2 = grad_app.on_run_preprocessing(
        state.target_column,
        feature_cols,
        "classification",
        0.2,
        42,
        True,
        "median",
        "most_frequent",
        "standard",
        "onehot",
        0,
        True,
        True,
        False,
        False,
        False,
        state,
    )
    state = res2[0]
    assert state.step_statuses()["preprocess"] is True

    res3 = grad_app.on_train_models(["Logistic Regression", "Random Forest"], 3, "Accuracy", state)
    state = res3[0]
    assert state.step_statuses()["train"] is True
    assert state.selected_model_name is not None

    bundle_path, bundle = export_model_bundle(state, state.selected_model_name, tmp_path)
    assert Path(bundle_path).exists()
    sample_df = bundle_to_sample_dataframe(bundle)
    pred_md, _, explain_df = grad_app.on_predict_single(sample_df, "", bundle)
    assert "Predicted" in pred_md
    assert not explain_df.empty
    plt.close("all")


def test_advanced_features_optuna_ensemble_pdp_tracker_drift_and_api(tmp_path: Path):
    """Verify Optuna tuning, ensembling, PDP, experiment tracker, drift alerts, and FastAPI."""
    from fastapi.testclient import TestClient

    from src.api import create_inference_api
    from src.evaluator import create_pdp_figure
    from src.tracker import load_experiment_history, log_experiments
    from src.trainer import build_ensemble_model, tune_top_model_with_optuna

    state = PipelineState()
    df, target = load_sample_dataset("Customer Churn (Mixed Classification)")
    state.dataset_name = "Customer Churn (Mixed Classification)"
    state.raw_df = df
    state.target_column = target
    state.detected_task_type = "classification"

    feature_cols = [c for c in df.columns if c != target]
    cfg = PreprocessConfig(
        target_column=target,
        feature_columns=feature_cols,
        task_type="classification",
        polynomial_features=True,
        balance_classes=True,
    )
    prepare_data_and_preprocessor(state, cfg)

    train_and_compare_models(
        state=state,
        selected_model_names=["Logistic Regression", "Random Forest"],
        cv_folds=2,
        primary_metric="F1 (weighted)",
    )

    lb_df, lb_fig, names, tune_md = tune_top_model_with_optuna(
        state=state,
        base_model_name="Random Forest",
        cv_folds=2,
        primary_metric="F1 (weighted)",
        n_trials=3,
    )
    assert "Tuned Random Forest" in names
    assert "Optuna Tuning Complete" in tune_md
    plt.close(lb_fig)

    lb_df, lb_fig, names, ens_md = build_ensemble_model(state, primary_metric="F1 (weighted)", strategy="voting")
    assert "Ensemble (Voting)" in names
    assert "Ensemble Built" in ens_md
    plt.close(lb_fig)

    pdp_fig = create_pdp_figure(state, "Ensemble (Voting)")
    assert pdp_fig is not None
    plt.close(pdp_fig)

    log_path = tmp_path / "experiments.json"
    hist_df = log_experiments(state, log_path)
    assert len(hist_df) == len(state.trained_models)
    assert len(load_experiment_history(log_path)) == len(state.trained_models)

    bundle_path, bundle = export_model_bundle(state, "Ensemble (Voting)", tmp_path)
    assert "feature_stats" in bundle

    # Trigger drift alert with extreme out-of-range numeric value
    sample_df = bundle_to_sample_dataframe(bundle)
    sample_df.loc[0, "monthly_charges"] = 99999.0
    pred_md, _ = predict_single(bundle, sample_df, "")
    assert "Drift Alert" in pred_md

    # FastAPI endpoint check
    api = create_inference_api(bundle_path)
    client = TestClient(api)
    health_resp = client.get("/health")
    assert health_resp.status_code == 200
    assert health_resp.json()["status"] == "ok"

    sample_payload = json.loads(bundle_to_sample_json(bundle))
    pred_resp = client.post("/predict", json={"features": sample_payload})
    assert pred_resp.status_code == 200
    assert "summary" in pred_resp.json()


def test_calibration_pr_threshold_tfidf_explain_and_docker(tmp_path: Path):
    """Verify calibration, PR threshold tuning, TF-IDF text extraction, per-row XAI, and Dockerfile."""
    from src.evaluator import create_pr_threshold_analysis
    from src.exporter import explain_single_prediction, generate_docker_bundle
    from src.trainer import calibrate_selected_model

    state = PipelineState()
    df, target = load_sample_dataset("Customer Churn (Mixed Classification)")
    # Add a free-text column to exercise TF-IDF extraction
    df["customer_note"] = [
        "happy long term customer with great service" if i % 2 == 0 else "frequent billing issue and slow internet"
        for i in range(len(df))
    ]
    state.dataset_name = "Churn With Text"
    state.raw_df = df
    state.target_column = target
    state.detected_task_type = "classification"

    feature_cols = [c for c in df.columns if c != target]
    cfg = PreprocessConfig(
        target_column=target,
        feature_columns=feature_cols,
        task_type="classification",
        extract_text_features=True,
    )
    prepare_data_and_preprocessor(state, cfg)
    assert any("customer_note_" in f for f in state.transformed_feature_names)

    train_and_compare_models(state, ["Random Forest"], cv_folds=2, primary_metric="F1 (weighted)")
    lb_df, lb_fig, names, cal_md = calibrate_selected_model(state, "Random Forest", "F1 (weighted)")
    assert "Calibrated Random Forest" in names
    assert "Probability Calibration Complete" in cal_md
    plt.close(lb_fig)

    pr_md, pr_fig = create_pr_threshold_analysis(state, "Calibrated Random Forest", threshold=0.40)
    assert "Threshold Analysis" in pr_md
    plt.close(pr_fig)

    bundle_path, bundle = export_model_bundle(state, "Calibrated Random Forest", tmp_path)
    sample_df = bundle_to_sample_dataframe(bundle)
    sample_df.loc[0, "monthly_charges"] = float(sample_df.loc[0, "monthly_charges"] or 50.0) + 25.0
    explain_df = explain_single_prediction(bundle, sample_df, "")
    assert not explain_df.empty
    assert "Impact" in explain_df.columns

    dockerfile_path = generate_docker_bundle(bundle_path, tmp_path)
    assert Path(dockerfile_path).exists()
    assert "uvicorn" in Path(dockerfile_path).read_text(encoding="utf-8")


def test_chronological_split_conformal_interval_and_ks_drift(tmp_path: Path):
    """Verify chronological split + TimeSeriesSplit, 90% conformal interval, and KS-test batch drift."""
    state = PipelineState()
    df, target = load_sample_dataset("House Prices (Mixed Regression)")
    state.dataset_name = "House Prices"
    state.raw_df = df
    state.target_column = target
    state.detected_task_type = "regression"

    feature_cols = [c for c in df.columns if c != target]
    cfg = PreprocessConfig(
        target_column=target,
        feature_columns=feature_cols,
        task_type="regression",
        chronological_split=True,
    )
    prepare_data_and_preprocessor(state, cfg)
    train_and_compare_models(state, ["Ridge Regression"], cv_folds=3, primary_metric="R2")

    bundle_path, bundle = export_model_bundle(state, "Ridge Regression", tmp_path)
    assert bundle["conformal_q90"] is not None

    sample_df = bundle_to_sample_dataframe(bundle)
    pred_md, _ = predict_single(bundle, sample_df, "")
    assert "90% Conformal Interval" in pred_md

    # Create a strongly shifted batch CSV to trigger KS-test drift alert
    drifted_batch = state.X_test.head(30).copy()
    drifted_batch["sqft"] = 9500.0
    batch_csv = tmp_path / "drifted.csv"
    drifted_batch.to_csv(batch_csv, index=False)
    batch_md, _, _ = predict_batch_csv(bundle, str(batch_csv), tmp_path)
    assert "Dataset Drift Alert (KS-Test p < 0.01)" in batch_md


def test_api_snippets_and_champion_challenger(tmp_path: Path):
    """Verify API snippet generation and Champion vs. Challenger bundle comparison."""
    from src.exporter import compare_two_bundles, generate_api_snippets

    state = PipelineState()
    df, target = load_sample_dataset("Iris (Classification)")
    state.dataset_name = "Iris"
    state.raw_df = df
    state.target_column = target
    state.detected_task_type = "classification"

    cfg = PreprocessConfig(target_column=target, feature_columns=[c for c in df.columns if c != target], task_type="classification")
    prepare_data_and_preprocessor(state, cfg)
    train_and_compare_models(state, ["Logistic Regression", "Random Forest"], cv_folds=2, primary_metric="Accuracy")

    champ_path, champ_bundle = export_model_bundle(state, "Logistic Regression", tmp_path)
    chall_path, _ = export_model_bundle(state, "Random Forest", tmp_path)

    snippets = generate_api_snippets(champ_bundle)
    assert "requests.post" in snippets
    assert "curl -X POST" in snippets

    csv_path = tmp_path / "compare.csv"
    state.X_test.head(15).to_csv(csv_path, index=False)
    comp_md, comp_df = compare_two_bundles(champ_path, chall_path, str(csv_path))
    assert "Prediction Agreement" in comp_md
    assert len(comp_df) == 15


def test_parquet_loader_and_model_card(tmp_path: Path):
    """Verify Parquet file loading and Model Card markdown export."""
    from src.exporter import generate_model_card

    df, target = load_sample_dataset("Iris (Classification)")
    pq_path = tmp_path / "iris.parquet"
    df.to_parquet(pq_path, index=False)
    loaded_df, default_target = load_csv_file(str(pq_path))
    assert loaded_df.shape == df.shape
    assert default_target == target

    state = PipelineState(dataset_name="Iris Parquet", raw_df=loaded_df, target_column=target, detected_task_type="classification")
    cfg = PreprocessConfig(target_column=target, feature_columns=[c for c in loaded_df.columns if c != target], task_type="classification")
    prepare_data_and_preprocessor(state, cfg)
    train_and_compare_models(state, ["Logistic Regression"], cv_folds=2, primary_metric="Accuracy")
    _, bundle = export_model_bundle(state, "Logistic Regression", tmp_path)

    card_path = generate_model_card(bundle, tmp_path)
    assert Path(card_path).exists()
    assert "Model Card: Logistic Regression" in Path(card_path).read_text(encoding="utf-8")


def test_sqlite_plotly_and_drift_retrain_check(tmp_path: Path):
    """Verify SQLite table loading, Plotly leaderboard figure, and drift-retrain check."""
    import sqlite3

    from src.data_loader import list_sqlite_tables, load_sqlite_table
    from src.exporter import check_drift_and_recommend_retrain
    from src.trainer import create_interactive_leaderboard_plot

    df, target = load_sample_dataset("Iris (Classification)")
    db_path = tmp_path / "sample.db"
    with sqlite3.connect(db_path) as conn:
        df.to_sql("iris_data", conn, index=False)

    tables = list_sqlite_tables(str(db_path))
    assert "iris_data" in tables
    loaded_df, default_target = load_sqlite_table(str(db_path), "iris_data")
    assert loaded_df.shape == df.shape
    assert default_target == target

    state = PipelineState(dataset_name="Iris SQLite", raw_df=loaded_df, target_column=target, detected_task_type="classification")
    cfg = PreprocessConfig(target_column=target, feature_columns=[c for c in loaded_df.columns if c != target], task_type="classification")
    prepare_data_and_preprocessor(state, cfg)
    lb_df, _, _, _ = train_and_compare_models(state, ["Logistic Regression", "Random Forest"], cv_folds=2, primary_metric="Accuracy")

    plotly_fig = create_interactive_leaderboard_plot(lb_df, "Accuracy")
    assert len(plotly_fig.data) == 1

    _, bundle = export_model_bundle(state, "Random Forest", tmp_path)
    shifted = state.X_test.head(20).copy()
    shifted[shifted.columns[0]] = 999.0
    csv_path = tmp_path / "shifted.csv"
    shifted.to_csv(csv_path, index=False)

    report = check_drift_and_recommend_retrain(bundle, str(csv_path))
    assert report["retrain_recommended"] is True
    assert len(report["drifted_columns"]) >= 1


def test_correlation_pruning_learning_curve_and_sqlite_export(tmp_path: Path):
    """Verify correlation pruning helper, learning curve plot, and SQLite batch export."""
    import sqlite3

    from src.evaluator import create_learning_curve_figure
    from src.exporter import predict_batch_to_sqlite
    from src.preprocessor import find_highly_correlated_features

    df, target = load_sample_dataset("Iris (Classification)")
    df["dup_sepal"] = df[df.columns[0]] * 1.0001
    redundant = find_highly_correlated_features(df, [c for c in df.columns if c != target], threshold=0.95)
    assert "dup_sepal" in redundant

    state = PipelineState(dataset_name="Iris LC", raw_df=df, target_column=target, detected_task_type="classification")
    cfg = PreprocessConfig(target_column=target, feature_columns=[c for c in df.columns if c != target], task_type="classification")
    prepare_data_and_preprocessor(state, cfg)
    train_and_compare_models(state, ["Logistic Regression"], cv_folds=2, primary_metric="Accuracy")

    lc_fig = create_learning_curve_figure(state, "Logistic Regression")
    assert lc_fig is not None
    plt.close(lc_fig)

    _, bundle = export_model_bundle(state, "Logistic Regression", tmp_path)
    csv_in = tmp_path / "batch.csv"
    state.X_test.head(10).to_csv(csv_in, index=False)
    db_out = tmp_path / "preds.db"
    n_written = predict_batch_to_sqlite(bundle, str(csv_in), db_out, table_name="iris_preds")
    assert n_written == 10
    with sqlite3.connect(db_out) as conn:
        saved = pd.read_sql_query("SELECT * FROM iris_preds", conn)
    assert len(saved) == 10
    assert f"predicted_{target}" in saved.columns
