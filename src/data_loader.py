"""Data loading, profiling, and exploratory visualization utilities."""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.datasets import load_breast_cancer, load_diabetes, load_iris

SAMPLE_DATASETS: dict[str, str] = {
    "Customer Churn (Mixed Classification)": "churn",
    "Iris (Classification)": "iris",
    "Breast Cancer (Classification)": "breast_cancer",
    "House Prices (Mixed Regression)": "house_prices",
    "Diabetes (Regression)": "diabetes",
}


def _make_churn_dataset(n_rows: int = 600, seed: int = 42) -> tuple[pd.DataFrame, str]:
    """Generate a deterministic mixed-type classification dataset with missing values."""
    rng = np.random.default_rng(seed)
    tenure = rng.integers(1, 72, size=n_rows).astype(float)
    monthly_charges = np.round(rng.uniform(25.0, 120.0, size=n_rows), 2)
    support_tickets = rng.poisson(1.6, size=n_rows).astype(float)
    age = rng.integers(19, 75, size=n_rows).astype(float)
    contract = rng.choice(["Month-to-month", "One year", "Two year"], size=n_rows, p=[0.55, 0.25, 0.20])
    internet = rng.choice(["Fiber optic", "DSL", "None"], size=n_rows, p=[0.48, 0.37, 0.15])
    payment = rng.choice(
        ["Electronic check", "Credit card", "Bank transfer"],
        size=n_rows,
        p=[0.45, 0.30, 0.25],
    )

    logits = (
        -0.035 * tenure
        + 0.024 * monthly_charges
        + 0.42 * support_tickets
        + np.where(contract == "Month-to-month", 1.15, np.where(contract == "One year", -0.25, -1.1))
        + np.where(internet == "Fiber optic", 0.45, -0.15)
        + np.where(payment == "Electronic check", 0.35, -0.1)
        - 1.4
    )
    probs = 1.0 / (1.0 + np.exp(-logits))
    churn = np.where(rng.random(n_rows) < probs, "Yes", "No")

    df = pd.DataFrame(
        {
            "age": age,
            "tenure_months": tenure,
            "monthly_charges": monthly_charges,
            "support_tickets": support_tickets,
            "contract_type": contract,
            "internet_service": internet,
            "payment_method": payment,
            "churn": churn,
        }
    )

    # Inject realistic ~4% missingness into feature columns
    for col in ["age", "tenure_months", "monthly_charges", "internet_service"]:
        mask = rng.random(n_rows) < 0.04
        df.loc[mask, col] = np.nan

    return df, "churn"


def _make_house_prices_dataset(n_rows: int = 600, seed: int = 42) -> tuple[pd.DataFrame, str]:
    """Generate a deterministic mixed-type regression dataset with missing values."""
    rng = np.random.default_rng(seed)
    sqft = np.round(rng.normal(1850, 520, size=n_rows).clip(650, 4200), 0)
    bedrooms = rng.integers(1, 6, size=n_rows).astype(float)
    bathrooms = np.round(bedrooms * 0.65 + rng.uniform(0.3, 1.0, size=n_rows), 1)
    house_age = rng.integers(0, 65, size=n_rows).astype(float)
    neighborhood = rng.choice(["Downtown", "Suburb", "Riverside", "Hillside"], size=n_rows, p=[0.25, 0.4, 0.2, 0.15])
    condition = rng.choice(["Needs Work", "Good", "Renovated"], size=n_rows, p=[0.2, 0.55, 0.25])

    neighborhood_bonus = np.select(
        [neighborhood == "Downtown", neighborhood == "Riverside", neighborhood == "Hillside"],
        [85.0, 65.0, 50.0],
        default=20.0,
    )
    condition_bonus = np.select(
        [condition == "Renovated", condition == "Good"],
        [55.0, 20.0],
        default=-25.0,
    )
    noise = rng.normal(0.0, 22.0, size=n_rows)
    price_k = np.round(
        80.0 + 0.16 * sqft + 14.0 * bedrooms + 18.0 * bathrooms - 0.9 * house_age + neighborhood_bonus + condition_bonus + noise,
        1,
    )

    df = pd.DataFrame(
        {
            "sqft": sqft,
            "bedrooms": bedrooms,
            "bathrooms": bathrooms,
            "house_age": house_age,
            "neighborhood": neighborhood,
            "condition": condition,
            "price_k": price_k,
        }
    )

    for col in ["sqft", "house_age", "condition"]:
        mask = rng.random(n_rows) < 0.04
        df.loc[mask, col] = np.nan

    return df, "price_k"


def load_sample_dataset(label: str) -> tuple[pd.DataFrame, str]:
    """Load one of the built-in sample datasets and return (df, default_target)."""
    key = SAMPLE_DATASETS.get(label)
    if key == "churn":
        return _make_churn_dataset()
    if key == "house_prices":
        return _make_house_prices_dataset()
    if key == "iris":
        bunch = load_iris(as_frame=True)
        df = bunch.frame.copy()
        target_names = list(bunch.target_names)
        df["species"] = df["target"].map(lambda idx: target_names[int(idx)])
        df = df.drop(columns=["target"])
        return df, "species"
    if key == "breast_cancer":
        bunch = load_breast_cancer(as_frame=True)
        df = bunch.frame.copy()
        target_names = list(bunch.target_names)
        df["diagnosis"] = df["target"].map(lambda idx: target_names[int(idx)])
        df = df.drop(columns=["target"])
        return df, "diagnosis"
    if key == "diabetes":
        bunch = load_diabetes(as_frame=True)
        df = bunch.frame.copy()
        df = df.rename(columns={"target": "disease_progression"})
        return df, "disease_progression"
    raise ValueError(f"Unknown sample dataset: {label}")


def load_csv_file(file_path: str) -> tuple[pd.DataFrame, str]:
    """Load a user CSV, Parquet, or Excel file with encoding fallbacks and basic validation."""
    lower = file_path.lower()
    df: pd.DataFrame | None = None
    if lower.endswith(".parquet"):
        df = pd.read_parquet(file_path)
    elif lower.endswith((".xlsx", ".xls")):
        df = pd.read_excel(file_path)
    else:
        last_err: Exception | None = None
        for encoding in ("utf-8", "utf-8-sig", "latin1"):
            try:
                df = pd.read_csv(file_path, encoding=encoding)
                break
            except UnicodeDecodeError as exc:
                last_err = exc
        if df is None:
            raise ValueError(f"Unable to decode CSV file: {last_err}")
    if df.empty or df.shape[1] < 2:
        raise ValueError("File must contain at least 2 columns and 1 or more rows.")
    if df.shape[0] < 10:
        raise ValueError("File must contain at least 10 rows for train/test splitting.")
    return df, str(df.columns[-1])


def infer_task_type(df: pd.DataFrame, target_column: str) -> str:
    """Heuristically classify a target column as classification or regression."""
    series = df[target_column].dropna()
    if series.empty:
        return "classification"
    if (
        pd.api.types.is_bool_dtype(series)
        or pd.api.types.is_object_dtype(series)
        or pd.api.types.is_string_dtype(series)
        or isinstance(series.dtype, pd.CategoricalDtype)
    ):
        return "classification"
    n_unique = series.nunique()
    if n_unique <= 15 and (n_unique / max(len(series), 1) <= 0.05 or np.all(np.isclose(series, np.round(series)))):
        return "classification"
    return "regression"


def profile_dataframe(df: pd.DataFrame) -> tuple[str, pd.DataFrame]:
    """Build a markdown summary and per-column profile DataFrame."""
    n_rows, n_cols = df.shape
    total_missing = int(df.isna().sum().sum())
    dup_count = int(df.duplicated().sum())
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    cat_cols = [c for c in df.columns if c not in numeric_cols]

    summary_md = (
        f"### Dataset Overview\n"
        f"- **Rows:** `{n_rows:,}` | **Columns:** `{n_cols}`\n"
        f"- **Numeric columns:** `{len(numeric_cols)}` | **Categorical / Text columns:** `{len(cat_cols)}`\n"
        f"- **Missing cells:** `{total_missing:,}` ({(total_missing / max(n_rows * n_cols, 1)) * 100:.2f}%)\n"
        f"- **Duplicate rows:** `{dup_count:,}`"
    )

    warnings: list[str] = []
    for col in df.columns:
        s = df[col].dropna()
        if s.nunique() <= 1:
            warnings.append(f"Constant/near-zero variance column: `{col}`")
        elif col in numeric_cols and len(s) >= 10:
            q1, q3 = s.quantile(0.25), s.quantile(0.75)
            iqr = q3 - q1
            if iqr > 0:
                outliers = int(((s < q1 - 3.0 * iqr) | (s > q3 + 3.0 * iqr)).sum())
                if outliers > max(3, int(0.03 * len(s))):
                    warnings.append(f"Extreme outliers in `{col}` ({outliers} rows)")
    if warnings:
        summary_md += "\n\n**Data Quality Warnings:**\n" + "\n".join(f"- {w}" for w in warnings[:6])

    rows = []
    for col in df.columns:
        s = df[col]
        miss = int(s.isna().sum())
        samples = ", ".join(str(v) for v in s.dropna().head(3).tolist())
        rows.append(
            {
                "Column": col,
                "Dtype": str(s.dtype),
                "Missing": miss,
                "Missing %": round(miss / max(n_rows, 1) * 100, 2),
                "Unique": int(s.nunique(dropna=True)),
                "Sample Values": samples[:60],
            }
        )
    return summary_md, pd.DataFrame(rows)


def create_eda_figure(df: pd.DataFrame, target_column: str, task_type: str) -> plt.Figure:
    """Create a 2-panel EDA figure: target distribution and numeric correlation heatmap."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.4))
    fig.patch.set_facecolor("#ffffff")

    # Left panel: Target distribution
    ax_left = axes[0]
    target_series = df[target_column].dropna()
    if task_type == "classification":
        counts = target_series.astype(str).value_counts().head(15)
        bars = ax_left.bar(counts.index, counts.values, color="#3b82f6", edgecolor="#1d4ed8", alpha=0.88)
        ax_left.set_title(f"Target Distribution: {target_column} (Classification)", fontsize=11, fontweight="bold")
        ax_left.set_ylabel("Count")
        ax_left.tick_params(axis="x", rotation=25)
        for bar in bars:
            height = bar.get_height()
            ax_left.annotate(
                f"{int(height)}",
                xy=(bar.get_x() + bar.get_width() / 2, height),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=8,
            )
    else:
        numeric_target = pd.to_numeric(target_series, errors="coerce").dropna()
        ax_left.hist(numeric_target, bins=25, color="#10b981", edgecolor="#047857", alpha=0.85)
        ax_left.set_title(f"Target Distribution: {target_column} (Regression)", fontsize=11, fontweight="bold")
        ax_left.set_xlabel(target_column)
        ax_left.set_ylabel("Frequency")
    ax_left.grid(axis="y", linestyle="--", alpha=0.35)

    # Right panel: Numeric correlation heatmap (top 10 numeric columns)
    ax_right = axes[1]
    num_df = df.select_dtypes(include=[np.number])
    if num_df.shape[1] >= 2:
        if num_df.shape[1] > 10:
            num_df = num_df.iloc[:, :10]
        corr = num_df.corr(numeric_only=True).fillna(0.0)
        im = ax_right.imshow(corr.values, cmap="coolwarm", vmin=-1, vmax=1, aspect="auto")
        ax_right.set_xticks(range(len(corr.columns)))
        ax_right.set_yticks(range(len(corr.columns)))
        ax_right.set_xticklabels(corr.columns, rotation=35, ha="right", fontsize=8)
        ax_right.set_yticklabels(corr.columns, fontsize=8)
        ax_right.set_title("Numeric Feature Correlation", fontsize=11, fontweight="bold")
        fig.colorbar(im, ax=ax_right, fraction=0.046, pad=0.04)
    else:
        missing_counts = df.isna().sum()
        missing_counts = missing_counts[missing_counts > 0]
        if not missing_counts.empty:
            ax_right.barh(missing_counts.index.astype(str), missing_counts.values, color="#f59e0b")
            ax_right.set_title("Missing Values by Column", fontsize=11, fontweight="bold")
            ax_right.set_xlabel("Missing Count")
        else:
            ax_right.text(0.5, 0.5, "Fewer than 2 numeric columns\nand 0 missing values.", ha="center", va="center")
            ax_right.set_axis_off()

    fig.tight_layout()
    return fig


def list_sqlite_tables(db_path: str) -> list[str]:
    """Return table names from a SQLite database file."""
    import sqlite3

    with sqlite3.connect(db_path) as conn:
        rows = conn.execute("SELECT name FROM sqlite_master WHERE type='table' ORDER BY name").fetchall()
    return [r[0] for r in rows]


def load_sqlite_table(db_path: str, table_name: str) -> tuple[pd.DataFrame, str]:
    """Load a table from a SQLite database and return (df, default_target)."""
    import sqlite3

    with sqlite3.connect(db_path) as conn:
        df = pd.read_sql_query(f'SELECT * FROM "{table_name}"', conn)
    if df.empty or df.shape[1] < 2:
        raise ValueError("SQLite table must contain at least 2 columns and 1 or more rows.")
    if df.shape[0] < 10:
        raise ValueError("SQLite table must contain at least 10 rows for train/test splitting.")
    return df, str(df.columns[-1])
