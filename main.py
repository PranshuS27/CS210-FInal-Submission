import os
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    precision_recall_curve,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from xgboost import XGBClassifier


@dataclass
class ClassifierEvaluation:
    """Structured outputs from preprocess, train, and test-set evaluation."""

    n_samples: int
    n_features: int
    target_value_counts: dict[int, int]
    target_value_rates: dict[int, float]
    n_train: int
    n_test: int
    classification_report_dict: dict[str, Any]
    confusion_matrix: np.ndarray
    roc_auc: float
    precision_recall_curve: tuple[np.ndarray, np.ndarray, np.ndarray]
    y_test: np.ndarray
    y_pred: np.ndarray
    y_proba_positive: np.ndarray
    importances: pd.Series
    model: XGBClassifier
    X: pd.DataFrame
    y: pd.Series
    X_test: pd.DataFrame
    numeric_medians: pd.Series


def fit_and_evaluate_classifier(df: pd.DataFrame) -> ClassifierEvaluation:
    X, y, numeric_medians = preprocess_for_classifier(df)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    model = XGBClassifier(
        n_estimators=200,
        random_state=42,
        n_jobs=-1,
        eval_metric="logloss",
    )
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    y_proba_positive = model.predict_proba(X_test)[:, 1]
    report = classification_report(
        y_test, y_pred, digits=4, zero_division=0, output_dict=True
    )
    cm = confusion_matrix(y_test, y_pred)
    roc = roc_auc_score(y_test, y_proba_positive)
    pr = precision_recall_curve(y_test, y_proba_positive)

    importances = pd.Series(model.feature_importances_, index=X.columns)
    importances = importances.sort_values(ascending=False)

    counts = y.value_counts().astype(int)
    rates = y.value_counts(normalize=True)
    return ClassifierEvaluation(
        n_samples=int(X.shape[0]),
        n_features=int(X.shape[1]),
        target_value_counts={int(k): int(v) for k, v in counts.items()},
        target_value_rates={int(k): float(v) for k, v in rates.items()},
        n_train=int(len(y_train)),
        n_test=int(len(y_test)),
        classification_report_dict=report,
        confusion_matrix=cm,
        roc_auc=float(roc),
        precision_recall_curve=pr,
        y_test=np.asarray(y_test),
        y_pred=np.asarray(y_pred),
        y_proba_positive=np.asarray(y_proba_positive),
        importances=importances,
        model=model,
        X=X,
        y=y,
        X_test=X_test,
        numeric_medians=numeric_medians,
    )


DROP_COLS_PREPROCESS = [
    "month_of_date",
    "time",
    "county",
    "municipality",
    "interstate",
    "agency",
    "crash_type",
    "fatalities_onboard",
    "municipality_norm",
    "county_norm",
    "municipality_norm_matched",
    "county_norm_matched",
    "match_method",
    "match_score",
    "municipality_socio",
    "municipality_norm_socio",
    "county_socio",
    "county_norm_socio",
    "cs_fips",
]

NUMERIC_COLS_PREPROCESS = [
    "month",
    "hour",
    "is_night",
    "is_weekend",
    "total_injured",
    "num_vehicles",
    "motorcycles_present",
    "trucks_present",
    "num_people",
    "mean_age",
    "young_driver_present",
    "seatbelt_rate",
    "alcohol_involved",
    "median_household_income",
    "poverty_rate",
    "population",
]

CATEGORICAL_COLS_PREPROCESS = [
    "road_system",
    "road_characteristics",
    "weather_conditions",
    "light_conditions",
]


def transform_for_classifier(
    df: pd.DataFrame, numeric_medians: pd.Series | None = None
) -> tuple[pd.DataFrame, pd.Series]:
    """
    Feature matrix for the classifier (numeric + one-hot categoricals).
    If numeric_medians is None, medians are computed from df (training path).
    Otherwise training-time medians are used (single-row / calculator inference).
    """
    df = df.copy()

    df["month_of_date"] = pd.to_datetime(df["month_of_date"], errors="coerce")
    df["month"] = df["month_of_date"].dt.month
    df["weekday"] = df["month_of_date"].dt.weekday
    df["is_weekend"] = df["weekday"].isin([5, 6]).astype(int)

    if "hour" not in df.columns:
        df["hour"] = np.nan
    df["hour"] = pd.to_numeric(df["hour"], errors="coerce")

    if "is_night" not in df.columns:
        df["is_night"] = np.nan
    df["is_night"] = df["is_night"].fillna(
        ((df["hour"] < 6) | (df["hour"] >= 20)).astype(int)
    ).astype(int)

    if numeric_medians is not None:
        for c in numeric_medians.index:
            if c not in df.columns:
                df[c] = np.nan
        for c in CATEGORICAL_COLS_PREPROCESS:
            if c not in df.columns:
                df[c] = np.nan

    df = df.drop(columns=[c for c in DROP_COLS_PREPROCESS if c in df.columns])

    numeric_cols = [c for c in NUMERIC_COLS_PREPROCESS if c in df.columns]

    if numeric_medians is None:
        medians = df[numeric_cols].median()
    else:
        medians = numeric_medians.reindex(numeric_cols).fillna(0)

    df[numeric_cols] = df[numeric_cols].fillna(medians)

    categorical_cols = [c for c in CATEGORICAL_COLS_PREPROCESS if c in df.columns]

    keep_cols = list(set(numeric_cols + categorical_cols))
    df = df[keep_cols]

    df[categorical_cols] = df[categorical_cols].fillna("<MISSING>")
    df = pd.get_dummies(df, columns=categorical_cols, dummy_na=False)

    return df, medians


def preprocess_for_classifier(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series, pd.Series]:
    y = df["fatal_crash"].astype(int)
    X, numeric_medians = transform_for_classifier(df, numeric_medians=None)
    return X, y, numeric_medians


def predict_fatal_crash(
    ev: ClassifierEvaluation, row: pd.DataFrame, threshold: float = 0.5
) -> tuple[int, float]:
    """
    Predict fatal crash for a single raw-data row (same columns as model_dataset.csv
    for fields used by transform_for_classifier). Returns (predicted_class, proba_positive).
    """
    if len(row) != 1:
        raise ValueError("row must be a one-row DataFrame")
    X, _ = transform_for_classifier(row, ev.numeric_medians)
    names = getattr(ev.model, "feature_names_in_", None)
    if names is None:
        raise AttributeError("Model has no feature_names_in_; fit with a pandas DataFrame.")
    X_aligned = X.reindex(columns=list(names), fill_value=0)
    proba = float(ev.model.predict_proba(X_aligned)[:, 1][0])
    pred = 1 if proba >= threshold else 0
    return pred, proba


def ensure_cleaned_dataset() -> str:
    output_file = "model_dataset.csv"
    if not os.path.exists(output_file):
            import dataset 

    return output_file


def load_cleaned_dataset() -> pd.DataFrame:

    output_file = ensure_cleaned_dataset()
    return pd.read_csv(output_file)


def plot_target_distribution(y: pd.Series, out_dir: str):
    try:
        import seaborn as sns
        import matplotlib.pyplot as plt
    except ImportError:
        print("Seaborn/matplotlib not installed; skipping plots.")
        print("Install them with: pip install matplotlib seaborn")
        return

    os.makedirs(out_dir, exist_ok=True)
    fig, ax = plt.subplots(figsize=(6, 4))
    sns.countplot(x=y, ax=ax)
    ax.set_title("Fatal crash distribution")
    ax.set_xlabel("fatal_crash")
    ax.set_ylabel("count")
    fig.savefig(os.path.join(out_dir, "target_distribution.png"), bbox_inches="tight")
    plt.close(fig)


def plot_feature_importance(importances: pd.Series, out_dir: str):
    try:
        import seaborn as sns
        import matplotlib.pyplot as plt
    except ImportError:
        print("Seaborn/matplotlib not installed; skipping plots.")
        print("Install them with: pip install matplotlib seaborn")
        return

    os.makedirs(out_dir, exist_ok=True)
    top_n = min(20, len(importances))
    fig, ax = plt.subplots(figsize=(10, 6))
    sns.barplot(x=importances.head(top_n), y=importances.head(top_n).index, ax=ax)
    ax.set_title("Top feature importances")
    ax.set_xlabel("importance")
    ax.set_ylabel("feature")
    fig.savefig(os.path.join(out_dir, "feature_importance.png"), bbox_inches="tight")
    plt.close(fig)


def plot_correlation_heatmap(df: pd.DataFrame, y: pd.Series, out_dir: str):
    try:
        import seaborn as sns
        import matplotlib.pyplot as plt
    except ImportError:
        print("Seaborn/matplotlib not installed; skipping plots.")
        print("Install them with: pip install matplotlib seaborn")
        return

    os.makedirs(out_dir, exist_ok=True)

    numeric = df.select_dtypes(include=["number"]).copy()
    numeric["fatal_crash"] = y

    corr = numeric.corr()

    fig, ax = plt.subplots(figsize=(12, 10))
    sns.heatmap(corr, annot=False, cmap="coolwarm", center=0, ax=ax)
    ax.set_title("Correlation matrix (numeric features + target)")
    fig.savefig(os.path.join(out_dir, "correlation_heatmap.png"), bbox_inches="tight")
    plt.close(fig)


def plot_pairplot(df: pd.DataFrame, y: pd.Series, features: list[str], out_dir: str):
    try:
        import seaborn as sns
        import matplotlib.pyplot as plt
    except ImportError:
        print("Seaborn/matplotlib not installed; skipping plots.")
        print("Install them with: pip install matplotlib seaborn")
        return

    os.makedirs(out_dir, exist_ok=True)

    plot_df = df[features].copy()
    plot_df["fatal_crash"] = y

    g = sns.pairplot(plot_df, hue="fatal_crash", corner=True, plot_kws={"alpha": 0.5})
    g.fig.suptitle("Pairplot of top features vs fatal_crash", y=1.02)
    g.fig.savefig(os.path.join(out_dir, "pairplot_top_features.png"), bbox_inches="tight")
    plt.close(g.fig)


def plot_shap_summary(model, X: pd.DataFrame, out_dir: str, max_display: int = 20):
    try:
        import shap
        import matplotlib.pyplot as plt
    except ImportError:
        print("shap not installed; skipping SHAP plots.")
        print("Install with: pip install shap")
        return

    os.makedirs(out_dir, exist_ok=True)

    try:
        explainer = shap.TreeExplainer(model)
        shap_values = explainer.shap_values(X)
    except Exception as e:
        print("Failed to compute SHAP values:", e)
        return

    if isinstance(shap_values, list) and len(shap_values) > 1:
        shap_values = shap_values[1]

    plt.figure(figsize=(10, 8))
    shap.summary_plot(shap_values, X, show=False, max_display=max_display)
    fig = plt.gcf()
    fig.savefig(os.path.join(out_dir, "shap_summary.png"), bbox_inches="tight")
    plt.close(fig)


def train_binary_classifier(df: pd.DataFrame, label: str = ""):
    ev = fit_and_evaluate_classifier(df)
    model_name = "XGBoost"

    print(f"\n=== {label} ===" if label else "")
    print("Prepared features:", (ev.n_samples, ev.n_features))
    print("Target distribution:")
    print(pd.Series(ev.target_value_rates, name="fatal_crash"))

    print(f"Training model: {model_name}")
    print(
        classification_report(
            ev.y_test, ev.y_pred, digits=4, zero_division=0
        )
    )

    print(f"\nTop 20 most important features (by {model_name} importance):")
    for feat, imp in ev.importances.head(20).items():
        print(f"  {feat}: {imp:.6f}")

    plot_dir = "plots"
    plot_target_distribution(ev.y, plot_dir)
    plot_feature_importance(ev.importances, plot_dir)

    plot_shap_summary(ev.model, ev.X_test, plot_dir)

    plot_correlation_heatmap(ev.X, ev.y, plot_dir)

    top_feats = ev.importances.index[:6].tolist()
    plot_pairplot(ev.X, ev.y, top_feats, plot_dir)

    print(f"Plots written to: {plot_dir}")


def main():
    df = load_cleaned_dataset()

    train_binary_classifier(df, label="All crashes")


if __name__ == "__main__":
    main()
