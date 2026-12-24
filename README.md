# End-to-End Machine Learning Pipeline Studio (Python + Gradio)

An interactive, 5-step tabular machine learning pipeline built with Python, scikit-learn, XGBoost, LightGBM, Matplotlib, and Gradio.

## Pipeline Stages

1. **Data & EDA (`src/data_loader.py`)**
   - Load built-in sample datasets (mixed classification, Iris, Breast Cancer, mixed regression, Diabetes) or upload any CSV file.
   - Automatic schema profiling, missing-value summary, target task inference, and exploratory plots.
2. **Preprocessing & Split (`src/preprocessor.py`)**
   - Leakage-free `train_test_split` and `ColumnTransformer` (numeric imputation & scaling, categorical imputation & encoding, optional `SelectKBest` feature selection).
3. **Model Training & Comparison (`src/trainer.py`)**
   - Cross-validated multi-model training inside full `sklearn.pipeline.Pipeline` objects (`LogisticRegression`/`Ridge`, `RandomForest`, `GradientBoosting`, `SVM`/`SVR`, `MLP`, `XGBoost`, `LightGBM`).
   - Sorted leaderboard and comparison chart.
4. **Evaluation & Diagnostics (`src/evaluator.py`)**
   - Classification: Confusion matrix, ROC curve, top feature importances, classification report, and misclassified-first error table.
   - Regression: Actual vs. predicted scatter, residual plot, top feature importances, error summary, and largest-error samples.
5. **Model Export & Inference (`src/exporter.py`)**
   - Export fitted end-to-end `Pipeline` + metadata as a `.joblib` bundle (or reload a previously exported bundle).
   - Run single-row interactive predictions (table or JSON) and batch CSV scoring with downloadable results.

## Run Locally

```bash
pip install -r requirements.txt
python app.py
```

## Run Tests

```bash
pytest -v
```
