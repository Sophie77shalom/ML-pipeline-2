"""Standalone FastAPI inference server for exported .joblib model bundles."""

from __future__ import annotations

import os
from typing import Any

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from src.exporter import load_model_bundle, predict_single


class PredictRequest(BaseModel):
    features: dict[str, Any]


def create_inference_api(bundle_path: str) -> FastAPI:
    """Create a FastAPI app serving predictions from an exported .joblib bundle."""
    bundle = load_model_bundle(bundle_path)
    app = FastAPI(
        title=f"ML Pipeline API - {bundle.get('model_name', 'Model')}",
        version="1.0.0",
    )

    @app.get("/health")
    def health() -> dict[str, Any]:
        return {
            "status": "ok",
            "model_name": bundle.get("model_name"),
            "task_type": bundle.get("task_type"),
            "target_column": bundle.get("target_column"),
            "feature_columns": bundle.get("feature_columns"),
        }

    @app.post("/predict")
    def predict(req: PredictRequest) -> dict[str, Any]:
        try:
            import json

            pred_md, details_df = predict_single(bundle, None, json.dumps(req.features))
            return {
                "summary": pred_md,
                "details": details_df.to_dict(orient="records"),
            }
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    return app


if __name__ == "__main__":
    import uvicorn

    bundle_env = os.environ.get("ML_BUNDLE_PATH", "")
    if not bundle_env:
        raise SystemExit("Set ML_BUNDLE_PATH to an exported .joblib bundle path.")
    uvicorn.run(create_inference_api(bundle_env), host="127.0.0.1", port=8000)
