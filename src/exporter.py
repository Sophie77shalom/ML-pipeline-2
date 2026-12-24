"""Model artifact export, loading, single-row inference, and batch CSV scoring."""

from __future__ import annotations

import json
import os
import re
from datetime import datetime
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from src.state import PipelineState


def _slugify(value: str) -> str:
    return re.sub(r"[^a-zA-Z0-9_-]+", "_", value).strip("_").lower() or "model"


def export_model_bundle(state: PipelineState, model_name: str, export_dir: str | Path) -> tuple[str, dict[str, Any]]:
    """Save the fitted sklearn Pipeline + metadata into a portable .joblib bundle."""
    if model_name not in state.trained_models:
        raise ValueError(f"Model '{model_name}' is not available to export.")
    if state.preprocess_config is None or state.X_test is None:
        raise ValueError("Preprocessing and training must be completed before exporting.")

    result = state.trained_models[model_name]
    export_path = Path(export_dir)
    export_path.mkdir(parents=True, exist_ok=True)

    sample_source = state.X_test if len(state.X_test) > 0 else state.X_train
    sample_row: dict[str, Any] = {}
    if sample_source is not None and len(sample_source) > 0:
        raw_dict = sample_source.iloc[0].to_dict()
        for k, v in raw_dict.items():
            if pd.isna(v):
                sample_row[k] = None
            elif isinstance(v, (np.integer, np.floating)):
                sample_row[k] = v.item()
            else:
                sample_row[k] = v

    feature_stats: dict[str, dict[str, Any]] = {}
    if state.X_train is not None:
        for col in state.numeric_features:
            s = pd.to_numeric(state.X_train[col], errors="coerce").dropna()
            if not s.empty:
                feature_stats[col] = {
                    "type": "numeric",
                    "q01": float(s.quantile(0.01)),
                    "q99": float(s.quantile(0.99)),
                    "sample": [float(v) for v in s.head(200).tolist()],
                }
        for col in state.categorical_features:
            cats = state.X_train[col].dropna().astype(str).unique().tolist()
            feature_stats[col] = {"type": "categorical", "known": cats[:100]}

    bundle: dict[str, Any] = {
        "pipeline": result.pipeline,
        "model_name": model_name,
        "dataset_name": state.dataset_name,
        "task_type": state.detected_task_type,
        "target_column": state.target_column,
        "feature_columns": list(state.preprocess_config.feature_columns),
        "numeric_features": list(state.numeric_features),
        "categorical_features": list(state.categorical_features),
        "class_names": list(state.class_names) if state.class_names else None,
        "metrics": dict(result.metrics),
        "sample_row": sample_row,
        "feature_stats": feature_stats,
        "conformal_q90": result.conformal_q90,
        "exported_at": datetime.now().isoformat(timespec="seconds"),
    }

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    filename = f"{_slugify(state.dataset_name or 'dataset')}_{_slugify(model_name)}_{timestamp}.joblib"
    full_path = str(export_path / filename)
    joblib.dump(bundle, full_path)
    state.exported_model_path = full_path
    return full_path, bundle


def load_model_bundle(bundle_path: str) -> dict[str, Any]:
    """Load and validate an exported .joblib model bundle."""
    bundle = joblib.load(bundle_path)
    required_keys = {"pipeline", "task_type", "target_column", "feature_columns"}
    if not isinstance(bundle, dict) or not required_keys.issubset(bundle.keys()):
        raise ValueError("Invalid model bundle file: missing required pipeline metadata.")
    return bundle


def _prepare_inference_df(bundle: dict[str, Any], df: pd.DataFrame) -> pd.DataFrame:
    """Align column order and coerce numeric/object dtypes to match training schema."""
    feature_cols: list[str] = bundle["feature_columns"]
    missing_cols = [c for c in feature_cols if c not in df.columns]
    if missing_cols:
        raise ValueError(f"Missing required feature columns: {', '.join(missing_cols)}")

    aligned = df[feature_cols].copy()
    numeric_cols = set(bundle.get("numeric_features", []))
    for col in feature_cols:
        if col in numeric_cols:
            aligned[col] = pd.to_numeric(aligned[col], errors="coerce")
        else:
            aligned[col] = aligned[col].where(~pd.isna(aligned[col]), np.nan).astype("object")
    return aligned


def bundle_to_sample_dataframe(bundle: dict[str, Any]) -> pd.DataFrame:
    """Build a 1-row DataFrame pre-populated with realistic sample values."""
    feature_cols: list[str] = bundle["feature_columns"]
    sample_row = bundle.get("sample_row", {})
    row = {col: sample_row.get(col, None) for col in feature_cols}
    return pd.DataFrame([row], columns=feature_cols)


def bundle_to_sample_json(bundle: dict[str, Any]) -> str:
    """Return formatted JSON string of the sample input row."""
    sample_df = bundle_to_sample_dataframe(bundle)
    record = sample_df.iloc[0].where(pd.notna(sample_df.iloc[0]), None).to_dict()
    return json.dumps(record, indent=2)


def predict_single(bundle: dict[str, Any], row_df: pd.DataFrame | None, json_override: str = "") -> tuple[str, pd.DataFrame]:
    """Run prediction on a single row from either JSON override or the interactive table."""
    if json_override and json_override.strip():
        parsed = json.loads(json_override)
        if not isinstance(parsed, dict):
            raise ValueError("JSON input must be a JSON object mapping feature names to values.")
        input_df = pd.DataFrame([parsed])
    elif row_df is not None and not row_df.empty:
        input_df = row_df.iloc[[0]].copy()
    else:
        raise ValueError("Provide a valid input row or JSON payload.")

    aligned = _prepare_inference_df(bundle, input_df)
    pipeline = bundle["pipeline"]
    pred = pipeline.predict(aligned)[0]

    target = bundle["target_column"]
    task_type = bundle["task_type"]
    class_names = bundle.get("class_names")

    drift_notes: list[str] = []
    feature_stats = bundle.get("feature_stats", {})
    for col, stats in feature_stats.items():
        if col not in aligned.columns:
            continue
        val = aligned[col].iloc[0]
        if pd.isna(val):
            continue
        if stats.get("type") == "numeric":
            v = float(val)
            if v < stats["q01"] or v > stats["q99"]:
                drift_notes.append(f"`{col}={v:.3g}` outside training 1%-99% range")
        elif stats.get("type") == "categorical":
            if str(val) not in stats.get("known", []):
                drift_notes.append(f"`{col}='{val}'` unseen in training")

    if task_type == "classification":
        pred_label = class_names[int(pred)] if class_names else str(pred)
        proba_df = pd.DataFrame()
        low_conf = False
        if hasattr(pipeline, "predict_proba"):
            try:
                probs = pipeline.predict_proba(aligned)[0]
                if float(np.max(probs)) < 0.60:
                    low_conf = True
                labels = class_names if class_names and len(class_names) == len(probs) else [str(i) for i in range(len(probs))]
                proba_df = pd.DataFrame(
                    [{"Class": lbl, "Probability": round(float(p), 4)} for lbl, p in zip(labels, probs)]
                ).sort_values("Probability", ascending=False)
            except Exception:
                proba_df = pd.DataFrame()
        md = f"### Predicted `{target}`: **`{pred_label}`**"
        if low_conf:
            md += "\n- **Alert:** Low prediction confidence (< 60%)."
        if drift_notes:
            md += "\n- **Drift Alert:** " + "; ".join(drift_notes[:4])
        return md, proba_df

    pred_val = float(pred)
    md = f"### Predicted `{target}`: **`{pred_val:,.4f}`**"
    q90 = bundle.get("conformal_q90")
    if q90 is not None:
        md += f"\n- **90% Conformal Interval:** `[{pred_val - q90:,.4f}, {pred_val + q90:,.4f}]`"
    if drift_notes:
        md += "\n- **Drift Alert:** " + "; ".join(drift_notes[:4])
    return md, pd.DataFrame([{"Target": target, "Predicted Value": round(pred_val, 4)}])


def predict_batch_csv(bundle: dict[str, Any], csv_path: str, output_dir: str | Path) -> tuple[str, pd.DataFrame, str]:
    """Score an uploaded CSV file and return summary, preview DataFrame, and download path."""
    df = pd.read_csv(csv_path)
    if df.empty:
        raise ValueError("Uploaded CSV for batch inference is empty.")

    aligned = _prepare_inference_df(bundle, df)
    pipeline = bundle["pipeline"]
    preds = pipeline.predict(aligned)

    out_df = df.copy()
    target_col = f"predicted_{bundle['target_column']}"
    class_names = bundle.get("class_names")

    if bundle["task_type"] == "classification":
        out_df[target_col] = [class_names[int(p)] if class_names else p for p in preds]
        if hasattr(pipeline, "predict_proba"):
            try:
                probs = pipeline.predict_proba(aligned)
                out_df["prediction_confidence"] = np.round(np.max(probs, axis=1), 4)
            except Exception:
                pass
    else:
        out_df[target_col] = np.round(np.asarray(preds, dtype=float), 4)

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_path = str(out_dir / f"batch_predictions_{timestamp}.csv")
    out_df.to_csv(out_path, index=False)

    drifted_cols: list[str] = []
    feature_stats = bundle.get("feature_stats", {})
    if len(aligned) >= 10 and feature_stats:
        from scipy.stats import ks_2samp

        for col, stats in feature_stats.items():
            if stats.get("type") == "numeric" and stats.get("sample") and col in aligned.columns:
                batch_vals = pd.to_numeric(aligned[col], errors="coerce").dropna().to_numpy()
                if len(batch_vals) >= 10:
                    _, p_val = ks_2samp(stats["sample"], batch_vals)
                    if p_val < 0.01:
                        drifted_cols.append(f"`{col}` (p={p_val:.3g})")

    summary_md = (
        f"### Batch Scoring Complete\n"
        f"- **Rows Scored:** `{len(out_df):,}`\n"
        f"- **Output Column:** `{target_col}`\n"
        f"- **Saved File:** `{os.path.basename(out_path)}`"
    )
    if drifted_cols:
        summary_md += "\n- **Dataset Drift Alert (KS-Test p < 0.01):** " + ", ".join(drifted_cols[:6])
    return summary_md, out_df.head(25), out_path


def explain_single_prediction(bundle: dict[str, Any], row_df: pd.DataFrame | None, json_override: str = "") -> pd.DataFrame:
    """Estimate per-feature local contributions by perturbing each feature to baseline."""
    if json_override and json_override.strip():
        parsed = json.loads(json_override)
        input_df = pd.DataFrame([parsed])
    elif row_df is not None and not row_df.empty:
        input_df = row_df.iloc[[0]].copy()
    else:
        raise ValueError("Provide a valid input row or JSON payload.")

    aligned = _prepare_inference_df(bundle, input_df)
    pipeline = bundle["pipeline"]
    baseline_row = bundle.get("sample_row", {})
    task_type = bundle["task_type"]

    if task_type == "classification" and hasattr(pipeline, "predict_proba"):
        base_probs = pipeline.predict_proba(aligned)[0]
        pred_idx = int(np.argmax(base_probs))
        base_score = float(base_probs[pred_idx])
    else:
        pred_idx = 0
        base_score = float(pipeline.predict(aligned)[0])

    contributions: list[dict[str, Any]] = []
    for col in bundle["feature_columns"]:
        perturbed = aligned.copy()
        baseline_val = baseline_row.get(col, np.nan)
        if str(aligned[col].iloc[0]) == str(baseline_val):
            continue
        perturbed[col] = baseline_val
        if task_type == "classification" and hasattr(pipeline, "predict_proba"):
            new_score = float(pipeline.predict_proba(perturbed)[0][pred_idx])
        else:
            new_score = float(pipeline.predict(perturbed)[0])
        delta = base_score - new_score
        contributions.append(
            {
                "Feature": col,
                "Input Value": str(aligned[col].iloc[0]),
                "Impact": round(delta, 4),
                "Direction": "Increases" if delta > 0 else ("Decreases" if delta < 0 else "Neutral"),
            }
        )

    if not contributions:
        return pd.DataFrame([{"Feature": "(Matches baseline)", "Input Value": "-", "Impact": 0.0, "Direction": "Neutral"}])

    return pd.DataFrame(contributions).sort_values(by="Impact", key=lambda s: s.abs(), ascending=False).head(10).reset_index(drop=True)


def generate_docker_bundle(bundle_path: str, output_dir: str | Path) -> str:
    """Generate a ready-to-build Dockerfile for serving the exported .joblib bundle via FastAPI."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    bundle_name = Path(bundle_path).name

    dockerfile_content = (
        "FROM python:3.12-slim\n"
        "WORKDIR /app\n"
        "COPY requirements.txt .\n"
        "RUN pip install --no-cache-dir -r requirements.txt\n"
        "COPY src/ ./src/\n"
        f"COPY exports/{bundle_name} ./model.joblib\n"
        "ENV ML_BUNDLE_PATH=/app/model.joblib\n"
        "EXPOSE 8000\n"
        'CMD ["uvicorn", "src.api:create_inference_api", "--factory", "--host", "0.0.0.0", "--port", "8000"]\n'
    )
    dockerfile_path = out_dir / "Dockerfile"
    dockerfile_path.write_text(dockerfile_content, encoding="utf-8")
    return str(dockerfile_path)


def generate_api_snippets(bundle: dict[str, Any]) -> str:
    """Generate ready-to-copy curl and Python requests snippets for the FastAPI endpoint."""
    sample_json = json.dumps({"features": bundle.get("sample_row", {})}, indent=2)
    single_line = json.dumps({"features": bundle.get("sample_row", {})})
    return (
        "### API Client Snippets (`http://127.0.0.1:8000/predict`)\n"
        "**Python (`requests`):**\n"
        "```python\n"
        "import requests\n"
        f"payload = {sample_json}\n"
        'resp = requests.post("http://127.0.0.1:8000/predict", json=payload)\n'
        "print(resp.json())\n"
        "```\n"
        "**cURL:**\n"
        "```bash\n"
        f"curl -X POST http://127.0.0.1:8000/predict -H 'Content-Type: application/json' -d '{single_line}'\n"
        "```"
    )


def compare_two_bundles(
    champion_path: str,
    challenger_path: str,
    csv_path: str,
) -> tuple[str, pd.DataFrame]:
    """Score the same CSV with two .joblib bundles and compare their predictions."""
    champ = load_model_bundle(champion_path)
    chall = load_model_bundle(challenger_path)
    df = pd.read_csv(csv_path)
    if df.empty:
        raise ValueError("Uploaded CSV for comparison is empty.")

    champ_aligned = _prepare_inference_df(champ, df)
    chall_aligned = _prepare_inference_df(chall, df)

    champ_preds = champ["pipeline"].predict(champ_aligned)
    chall_preds = chall["pipeline"].predict(chall_aligned)

    out_df = df.head(25).copy()
    out_df.insert(0, f"Champion ({champ.get('model_name', 'A')})", champ_preds[:25])
    out_df.insert(1, f"Challenger ({chall.get('model_name', 'B')})", chall_preds[:25])

    if champ["task_type"] == "classification" and chall["task_type"] == "classification":
        agreement = float(np.mean(champ_preds == chall_preds)) * 100.0
        summary = (
            f"### Champion vs. Challenger Comparison\n"
            f"- **Rows Compared:** `{len(df):,}`\n"
            f"- **Prediction Agreement:** `{agreement:.2f}%`"
        )
    else:
        mad = float(np.mean(np.abs(np.asarray(champ_preds, dtype=float) - np.asarray(chall_preds, dtype=float))))
        summary = (
            f"### Champion vs. Challenger Comparison\n"
            f"- **Rows Compared:** `{len(df):,}`\n"
            f"- **Mean Absolute Prediction Difference:** `{mad:,.4f}`"
        )
    return summary, out_df


def generate_model_card(bundle: dict[str, Any], output_dir: str | Path) -> str:
    """Generate a downloadable Markdown Model Card documenting the exported model."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    metrics_lines = "\n".join(
        f"- **{k}:** `{v:.4f}`" for k, v in bundle.get("metrics", {}).items() if pd.notna(v)
    )
    conformal_line = (
        f"- **90% Conformal Interval Half-Width:** `±{bundle['conformal_q90']:.4f}`\n"
        if bundle.get("conformal_q90") is not None
        else ""
    )
    card = (
        f"# Model Card: {bundle.get('model_name', 'ML Pipeline')}\n\n"
        f"- **Dataset:** `{bundle.get('dataset_name', 'custom')}`\n"
        f"- **Task Type:** `{bundle.get('task_type', '').title()}`\n"
        f"- **Target Column:** `{bundle.get('target_column', '')}`\n"
        f"- **Exported At:** `{bundle.get('exported_at', '')}`\n\n"
        f"## Performance Metrics (Test Set)\n"
        f"{metrics_lines}\n"
        f"{conformal_line}\n"
        f"## Input Features ({len(bundle.get('feature_columns', []))})\n"
        + "\n".join(f"- `{c}`" for c in bundle.get("feature_columns", []))
        + "\n"
    )
    card_path = out_dir / "model_card.md"
    card_path.write_text(card, encoding="utf-8")
    return str(card_path)


def check_drift_and_recommend_retrain(
    bundle: dict[str, Any],
    csv_path: str,
    p_threshold: float = 0.01,
) -> dict[str, Any]:
    """Run KS-test drift check on a new CSV and recommend retraining if drift is detected."""
    from scipy.stats import ks_2samp

    df = pd.read_csv(csv_path)
    aligned = _prepare_inference_df(bundle, df)
    drifted: list[dict[str, Any]] = []
    for col, stats in bundle.get("feature_stats", {}).items():
        if stats.get("type") == "numeric" and stats.get("sample") and col in aligned.columns:
            vals = pd.to_numeric(aligned[col], errors="coerce").dropna().to_numpy()
            if len(vals) >= 10:
                stat, p_val = ks_2samp(stats["sample"], vals)
                if p_val < p_threshold:
                    drifted.append({"column": col, "ks_stat": round(float(stat), 4), "p_value": float(p_val)})

    return {
        "rows_checked": len(aligned),
        "drifted_columns": drifted,
        "retrain_recommended": len(drifted) > 0,
    }


def predict_batch_to_sqlite(
    bundle: dict[str, Any],
    csv_path: str,
    db_path: str | Path,
    table_name: str = "predictions",
) -> int:
    """Score a CSV and write predictions directly into a SQLite table."""
    import sqlite3

    df = pd.read_csv(csv_path)
    aligned = _prepare_inference_df(bundle, df)
    preds = bundle["pipeline"].predict(aligned)
    out_df = df.copy()
    class_names = bundle.get("class_names")
    target_col = f"predicted_{bundle['target_column']}"
    if bundle["task_type"] == "classification":
        out_df[target_col] = [class_names[int(p)] if class_names else p for p in preds]
    else:
        out_df[target_col] = np.round(np.asarray(preds, dtype=float), 4)

    with sqlite3.connect(str(db_path)) as conn:
        out_df.to_sql(table_name, conn, if_exists="replace", index=False)
    return len(out_df)
