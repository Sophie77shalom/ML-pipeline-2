"""Lightweight JSON experiment history tracker."""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Any

import pandas as pd

from src.state import PipelineState


def log_experiments(state: PipelineState, log_path: str | Path) -> pd.DataFrame:
    """Append trained models from the current run to experiments.json and return history DataFrame."""
    path = Path(log_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    history: list[dict[str, Any]] = []
    if path.exists():
        try:
            history = json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            history = []

    ts = datetime.now().isoformat(timespec="seconds")
    for name, res in state.trained_models.items():
        entry: dict[str, Any] = {
            "Timestamp": ts,
            "Dataset": state.dataset_name or "custom",
            "Task": state.detected_task_type,
            "Target": state.target_column or "",
            "Model": name,
            "Train (s)": round(res.train_seconds, 3),
        }
        for k, v in res.metrics.items():
            if pd.notna(v):
                entry[k] = round(float(v), 4)
        history.append(entry)

    # Keep most recent 200 entries
    history = history[-200:]
    path.write_text(json.dumps(history, indent=2), encoding="utf-8")
    return pd.DataFrame(history[::-1])


def load_experiment_history(log_path: str | Path) -> pd.DataFrame:
    """Load experiment history as a DataFrame (newest first)."""
    path = Path(log_path)
    if not path.exists():
        return pd.DataFrame()
    try:
        history = json.loads(path.read_text(encoding="utf-8"))
        return pd.DataFrame(history[::-1])
    except Exception:
        return pd.DataFrame()
