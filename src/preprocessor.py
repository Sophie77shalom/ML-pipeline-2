"""Train/test splitting and scikit-learn ColumnTransformer preprocessing."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.feature_selection import SelectKBest, f_classif, f_regression
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import (
    LabelEncoder,
    MinMaxScaler,
    OneHotEncoder,
    OrdinalEncoder,
    PolynomialFeatures,
    RobustScaler,
    StandardScaler,
)

from src.state import PipelineState, PreprocessConfig


class DateFeatureExtractor(BaseEstimator, TransformerMixin):
    """Extract year, month, day, and dayofweek from datetime-parseable columns."""

    def __init__(self, columns: list[str] | None = None):
        self.columns = columns or []

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        df = pd.DataFrame(X, columns=self.columns) if not isinstance(X, pd.DataFrame) else X
        out = {}
        for col in self.columns:
            parsed = pd.to_datetime(df[col], errors="coerce")
            out[f"{col}_year"] = parsed.dt.year.fillna(0).astype(float)
            out[f"{col}_month"] = parsed.dt.month.fillna(0).astype(float)
            out[f"{col}_day"] = parsed.dt.day.fillna(0).astype(float)
            out[f"{col}_dayofweek"] = parsed.dt.dayofweek.fillna(0).astype(float)
        return pd.DataFrame(out, index=df.index).to_numpy()

    def get_feature_names_out(self, input_features=None):
        names = []
        for col in self.columns:
            names.extend([f"{col}_year", f"{col}_month", f"{col}_day", f"{col}_dayofweek"])
        return np.asarray(names, dtype=object)


def _detect_text_columns(df: pd.DataFrame, pure_cat_features: list[str]) -> list[str]:
    """Identify free-text columns (avg >= 3 words or high cardinality long strings)."""
    text_cols: list[str] = []
    for col in pure_cat_features:
        s = df[col].dropna().astype(str)
        if s.empty:
            continue
        avg_words = s.head(50).str.split().str.len().mean()
        avg_len = s.head(50).str.len().mean()
        if avg_words >= 3.0 or (s.nunique() > 30 and avg_len > 20):
            text_cols.append(col)
    return text_cols
def _detect_datetime_columns(df: pd.DataFrame, categorical_features: list[str]) -> list[str]:
    date_cols: list[str] = []
    for col in categorical_features:
        sample = df[col].dropna().astype(str).head(25)
        if sample.empty:
            continue
        parsed = pd.to_datetime(sample, errors="coerce", format="mixed")
        if parsed.notna().mean() >= 0.85:
            date_cols.append(col)
    return date_cols


def _build_scaler(name: str):
    if name == "standard":
        return StandardScaler()
    if name == "minmax":
        return MinMaxScaler()
    if name == "robust":
        return RobustScaler()
    return "passthrough"


def _build_encoder(name: str):
    if name == "ordinal":
        return OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)
    return OneHotEncoder(handle_unknown="ignore", sparse_output=False)


class TextFeatureExtractor(BaseEstimator, TransformerMixin):
    """Apply TF-IDF vectorization to a single text column, handling NaNs."""

    def __init__(self, max_features: int = 25):
        self.max_features = max_features
        self.vectorizer = TfidfVectorizer(max_features=max_features, stop_words="english")

    def fit(self, X, y=None):
        texts = pd.Series(np.asarray(X).ravel()).fillna("").astype(str)
        self.vectorizer.fit(texts)
        return self

    def transform(self, X):
        texts = pd.Series(np.asarray(X).ravel()).fillna("").astype(str)
        return self.vectorizer.transform(texts).toarray()

    def get_feature_names_out(self, input_features=None):
        prefix = input_features[0] if input_features is not None and len(input_features) > 0 else "text"
        return np.asarray([f"{prefix}_{t}" for t in self.vectorizer.get_feature_names_out()], dtype=object)


def build_preprocessor(
    numeric_features: list[str],
    categorical_features: list[str],
    config: PreprocessConfig,
    datetime_features: list[str] | None = None,
    text_features: list[str] | None = None,
) -> Pipeline | ColumnTransformer:
    """Create an unfitted preprocessing ColumnTransformer (plus optional poly/SelectKBest)."""
    transformers = []
    datetime_features = datetime_features or []
    text_features = text_features or []
    pure_cat_features = [c for c in categorical_features if c not in datetime_features and c not in text_features]

    if numeric_features:
        num_steps: list[tuple[str, object]] = [
            ("imputer", SimpleImputer(strategy=config.numeric_imputer)),
        ]
        if config.polynomial_features:
            num_steps.append(("poly", PolynomialFeatures(degree=2, include_bias=False)))
        scaler = _build_scaler(config.numeric_scaler)
        if scaler != "passthrough":
            num_steps.append(("scaler", scaler))
        transformers.append(("num", Pipeline(num_steps), numeric_features))

    if datetime_features:
        transformers.append(("dt", DateFeatureExtractor(datetime_features), datetime_features))

    for tcol in text_features:
        transformers.append((f"txt_{tcol}", TextFeatureExtractor(max_features=25), [tcol]))

    if pure_cat_features:
        fill_value = "missing" if config.categorical_imputer == "constant" else None
        cat_imputer = SimpleImputer(
            strategy=config.categorical_imputer,
            fill_value=fill_value,
        )
        cat_steps: list[tuple[str, object]] = [
            ("imputer", cat_imputer),
            ("encoder", _build_encoder(config.categorical_encoder)),
        ]
        transformers.append(("cat", Pipeline(cat_steps), pure_cat_features))

    col_transformer = ColumnTransformer(
        transformers=transformers,
        remainder="drop",
        verbose_feature_names_out=False,
    )

    if config.select_k_best and config.select_k_best > 0:
        score_func = f_classif if config.task_type == "classification" else f_regression
        return Pipeline(
            [
                ("columns", col_transformer),
                ("selector", SelectKBest(score_func=score_func, k=config.select_k_best)),
            ]
        )
    return col_transformer


def prepare_data_and_preprocessor(state: PipelineState, config: PreprocessConfig) -> tuple[str, pd.DataFrame]:
    """Validate target/features, split train/test, and fit a preview preprocessor on X_train."""
    if state.raw_df is None:
        raise ValueError("No dataset loaded. Complete Step 1 first.")
    if not config.feature_columns:
        raise ValueError("Select at least one feature column.")
    if config.target_column in config.feature_columns:
        raise ValueError("Target column cannot also be selected as a feature.")

    df = state.raw_df.copy()
    # Drop rows with missing target
    df = df.dropna(subset=[config.target_column]).reset_index(drop=True)
    if len(df) < 10:
        raise ValueError("At least 10 non-null target rows are required.")

    X = df[config.feature_columns].copy()
    y_raw = df[config.target_column].copy()

    # Classify feature dtypes
    numeric_features = [c for c in config.feature_columns if pd.api.types.is_numeric_dtype(X[c])]
    categorical_features = [c for c in config.feature_columns if c not in numeric_features]

    # Ensure categorical columns have clean string/object dtype for SimpleImputer
    for col in categorical_features:
        X[col] = X[col].astype("object")

    label_encoder = None
    class_names: list[str] | None = None
    if config.task_type == "classification":
        label_encoder = LabelEncoder()
        y_encoded = pd.Series(label_encoder.fit_transform(y_raw.astype(str)), name=config.target_column)
        class_names = [str(c) for c in label_encoder.classes_]
        if len(class_names) < 2:
            raise ValueError("Classification requires at least 2 distinct target classes.")
    else:
        y_encoded = pd.to_numeric(y_raw, errors="coerce")
        if y_encoded.isna().any():
            valid_mask = ~y_encoded.isna()
            X = X.loc[valid_mask].reset_index(drop=True)
            y_encoded = y_encoded.loc[valid_mask].reset_index(drop=True)
        if len(y_encoded) < 10:
            raise ValueError("Regression target does not have enough numeric rows.")

    stratify_target = None
    if not config.chronological_split and config.task_type == "classification" and config.stratify:
        min_class_count = int(y_encoded.value_counts().min())
        if min_class_count >= 2:
            stratify_target = y_encoded

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y_encoded,
        test_size=config.test_size,
        random_state=config.random_state,
        shuffle=not config.chronological_split,
        stratify=stratify_target,
    )

    datetime_features = _detect_datetime_columns(X_train, categorical_features) if config.extract_datetime_features else []
    remaining_cat = [c for c in categorical_features if c not in datetime_features]
    text_features = _detect_text_columns(X_train, remaining_cat) if config.extract_text_features else []
    preprocessor = build_preprocessor(
        numeric_features,
        categorical_features,
        config,
        datetime_features=datetime_features,
        text_features=text_features,
    )

    # Fit a preview copy only on X_train to report exact transformed shapes & feature names
    if config.select_k_best and config.select_k_best > 0:
        # Clamp k to max available features after ColumnTransformer
        col_only = preprocessor.named_steps["columns"]
        X_tmp = col_only.fit_transform(X_train, y_train)
        max_k = X_tmp.shape[1]
        if config.select_k_best > max_k:
            config.select_k_best = max_k
            preprocessor = build_preprocessor(
                numeric_features,
                categorical_features,
                config,
                datetime_features=datetime_features,
                text_features=text_features,
            )

    from sklearn.base import clone

    preview_prep = clone(preprocessor)
    X_train_proc = preview_prep.fit_transform(X_train, y_train)
    X_test_proc = preview_prep.transform(X_test)

    try:
        feature_names = list(preview_prep.get_feature_names_out())
    except Exception:
        feature_names = [f"feature_{i}" for i in range(X_train_proc.shape[1])]

    # Update state (clearing downstream training/export results since data split changed)
    state.target_column = config.target_column
    state.detected_task_type = config.task_type
    state.preprocess_config = config
    state.preprocessor = preprocessor
    state.X_train = X_train.reset_index(drop=True)
    state.X_test = X_test.reset_index(drop=True)
    state.y_train = y_train.reset_index(drop=True)
    state.y_test = y_test.reset_index(drop=True)
    state.label_encoder = label_encoder
    state.class_names = class_names
    state.numeric_features = numeric_features
    state.categorical_features = categorical_features
    state.transformed_feature_names = feature_names
    state.trained_models = {}
    state.leaderboard_df = None
    state.selected_model_name = None
    state.exported_model_path = None

    preview_df = pd.DataFrame(X_train_proc[:10], columns=feature_names)
    summary_md = (
        f"### Preprocessing & Split Complete\n"
        f"- **Task Type:** `{config.task_type.title()}` | **Target:** `{config.target_column}`\n"
        f"- **Train Rows:** `{len(X_train):,}` | **Test Rows:** `{len(X_test):,}` "
        f"(Test split: `{config.test_size:.0%}`)\n"
        f"- **Raw Features:** `{len(config.feature_columns)}` "
        f"(`{len(numeric_features)}` numeric, `{len(categorical_features)}` categorical)\n"
        f"- **Engineered Feature Count:** `{X_train_proc.shape[1]}` "
        f"(Transformed test shape: `{X_test_proc.shape}`)"
    )
    if class_names:
        summary_md += f"\n- **Classes ({len(class_names)}):** `{', '.join(class_names)}`"

    return summary_md, preview_df


def find_highly_correlated_features(
    df: pd.DataFrame,
    numeric_features: list[str],
    threshold: float = 0.95,
) -> list[str]:
    """Return redundant numeric columns whose absolute correlation exceeds threshold."""
    cols = [c for c in numeric_features if c in df.columns]
    if len(cols) < 2:
        return []
    corr = df[cols].corr(numeric_only=True).abs()
    upper = corr.where(np.triu(np.ones(corr.shape), k=1).astype(bool))
    return [col for col in upper.columns if any(upper[col] > threshold)]
