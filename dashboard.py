
from __future__ import annotations

from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from sklearn.metrics import roc_curve

from main import (
    CATEGORICAL_COLS_PREPROCESS,
    ClassifierEvaluation,
    NUMERIC_COLS_PREPROCESS,
    fit_and_evaluate_classifier,
    load_cleaned_dataset,
    predict_fatal_crash,
)

DATA_PATH = Path("model_dataset.csv")
PLOT_DIR = Path("plots")
PLOT_FILES = [
    ("Target distribution", "target_distribution.png"),
    ("Feature importance (static)", "feature_importance.png"),
    ("Correlation heatmap", "correlation_heatmap.png"),
    ("Pairplot (top features)", "pairplot_top_features.png"),
    ("SHAP summary", "shap_summary.png"),
]


@st.cache_resource(show_spinner="Loading data and training model…")
@st.cache_data(show_spinner=False)
def _cached_reference_df(csv_mtime: float, csv_size: int) -> pd.DataFrame:
    _ = (csv_mtime, csv_size)
    return load_cleaned_dataset()


def _cached_evaluation(csv_mtime: float, csv_size: int) -> ClassifierEvaluation:
    _ = (csv_mtime, csv_size)
    df = load_cleaned_dataset()
    return fit_and_evaluate_classifier(df)


def _report_to_dataframe(report: dict) -> pd.DataFrame:
    rows = []
    for key, val in report.items():
        if isinstance(val, dict):
            row = {"class": key, **val}
            rows.append(row)
        else:
            rows.append({"class": key, "value": val})
    return pd.DataFrame(rows)


def _confusion_figure(cm, labels: list[str]) -> go.Figure:
    fig = go.Figure(
        data=go.Heatmap(
            z=cm,
            x=[f"Predicted {lab}" for lab in labels],
            y=[f"Actual {lab}" for lab in labels],
            colorscale="Blues",
            showscale=True,
            text=cm,
            texttemplate="%{text}",
            textfont={"size": 14},
        )
    )
    fig.update_layout(
        title="Confusion matrix (test set)",
        xaxis_side="bottom",
        height=400,
        margin=dict(l=80, r=40, t=60, b=80),
    )
    return fig


def _roc_figure(y_test, y_score) -> go.Figure:
    fpr, tpr, _ = roc_curve(y_test, y_score)
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=fpr, y=tpr, mode="lines", name="ROC"))
    fig.add_trace(
        go.Scatter(x=[0, 1], y=[0, 1], mode="lines", name="Chance", line=dict(dash="dash"))
    )
    fig.update_layout(
        title="ROC curve (test set)",
        xaxis_title="False positive rate",
        yaxis_title="True positive rate",
        height=450,
        yaxis=dict(scaleanchor="x", scaleratio=1),
    )
    return fig


def _pr_figure(precision, recall) -> go.Figure:
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=recall,
            y=precision,
            mode="lines",
            name="PR",
        )
    )
    fig.update_layout(
        title="Precision–recall curve (test set)",
        xaxis_title="Recall",
        yaxis_title="Precision",
        height=450,
        xaxis=dict(range=[0, 1.02]),
        yaxis=dict(range=[0, 1.02]),
    )
    return fig


def _importance_figure(importances: pd.Series, top_n: int) -> go.Figure:
    top = importances.head(top_n).iloc[::-1]
    fig = go.Figure(
        go.Bar(
            x=top.values,
            y=top.index.astype(str),
            orientation="h",
        )
    )
    fig.update_layout(
        title=f"Top {top_n} feature importances (XGBoost)",
        xaxis_title="Importance",
        yaxis_title="Feature",
        height=min(900, 120 + 22 * top_n),
        margin=dict(l=200, r=40, t=60, b=60),
    )
    return fig


_CALC_NUMERIC_COLS = [
    c
    for c in NUMERIC_COLS_PREPROCESS
    if c not in ("month", "is_weekend", "is_night")
]


def _default_numeric(ref: pd.Series) -> float:
    m = ref.median()
    if pd.isna(m):
        return 0.0
    return float(m)


def main() -> None:
    st.set_page_config(page_title="Crash model dashboard", layout="wide")
    st.title("Fatal crash classifier — model statistics")

    if not DATA_PATH.exists():
        st.error(
            f"Dataset not found: `{DATA_PATH}`. Run `python main.py` (or build the dataset) first."
        )
        st.stop()

    stat = DATA_PATH.stat()
    ev = _cached_evaluation(stat.st_mtime, stat.st_size)
    ref_df = _cached_reference_df(stat.st_mtime, stat.st_size)

    tab_overview, tab_perf, tab_features, tab_diag, tab_predict = st.tabs(
        ["Overview", "Performance", "Features", "Diagnostics (plots)", "Predict"]
    )

    with tab_overview:
        st.subheader("Dataset and split")
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Crashes (rows)", f"{ev.n_samples:,}")
        c2.metric("Features (after prep)", f"{ev.n_features:,}")
        c3.metric("Train rows", f"{ev.n_train:,}")
        c4.metric("Test rows", f"{ev.n_test:,}")

        pos_rate = ev.target_value_rates.get(1, 0.0)
        st.metric("Share of fatal crashes (full data)", f"{100 * pos_rate:.2f}%")

        st.subheader("Target class counts")
        st.dataframe(
            pd.DataFrame(
                [
                    {"fatal_crash": k, "count": v, "share": ev.target_value_rates.get(k, 0.0)}
                    for k, v in sorted(ev.target_value_counts.items())
                ]
            ),
            width="stretch",
            hide_index=True,
        )

        st.subheader("Model settings")
        st.markdown(
            "- **Estimator:** `XGBClassifier`\n"
            "- **n_estimators:** 200\n"
            "- **random_state:** 42\n"
            "- **eval_metric:** logloss\n"
            "- **Split:** 80% train / 20% test, stratified on `fatal_crash`"
        )

    with tab_perf:
        rep = ev.classification_report_dict
        acc = rep.get("accuracy")
        macro_f1 = rep.get("macro avg", {}).get("f1-score")

        m1, m2, m3 = st.columns(3)
        if acc is not None:
            m1.metric("Accuracy (test)", f"{acc:.4f}")
        if macro_f1 is not None:
            m2.metric("Macro F1 (test)", f"{macro_f1:.4f}")
        m3.metric("ROC-AUC (test)", f"{ev.roc_auc:.4f}")

        st.subheader("Classification report (test set)")
        st.dataframe(_report_to_dataframe(rep), width="stretch", hide_index=True)

        cm_labels = sorted(set(ev.y_test.tolist()) | set(ev.y_pred.tolist()))
        label_strs = [str(x) for x in cm_labels]

        col_a, col_b = st.columns(2)
        with col_a:
            st.plotly_chart(_confusion_figure(ev.confusion_matrix, label_strs), width="stretch")
        with col_b:
            st.plotly_chart(_roc_figure(ev.y_test, ev.y_proba_positive), width="stretch")

        prec, rec, _ = ev.precision_recall_curve
        st.plotly_chart(_pr_figure(prec, rec), width="stretch")

    with tab_features:
        st.caption(
            "Categorical fields (`road_system`, `road_characteristics`, "
            "`weather_conditions`, `light_conditions`) are one-hot encoded; "
            "importance is shown per resulting column."
        )
        max_n = min(40, len(ev.importances))
        top_n = st.slider("Number of features to show", min_value=5, max_value=max_n, value=min(20, max_n))
        st.plotly_chart(_importance_figure(ev.importances, top_n), width="stretch")

    with tab_diag:
        st.markdown(
            "These PNGs are produced by `python main.py`. "
            "If a file is missing, run the training script to regenerate `plots/`."
        )
        for title, fname in PLOT_FILES:
            path = PLOT_DIR / fname
            st.markdown(f"**{title}** (`{path}`)")
            if path.is_file():
                st.image(str(path), width="stretch")
            else:
                st.warning(f"File not found: `{path}`")

    with tab_predict:
        st.subheader("Fatal-crash calculator")
        st.caption(
            "Set features to match `model_dataset.csv`. Date and hour drive `month`, "
            "`weekday`, and `is_weekend` the same way as training."
        )

        d_col1, d_col2 = st.columns(2)
        with d_col1:
            if "month_of_date" in ref_df.columns:
                sample_date = pd.to_datetime(ref_df["month_of_date"], errors="coerce").median()
                if pd.isna(sample_date):
                    sample_date = pd.Timestamp("2020-06-15")
            else:
                sample_date = pd.Timestamp("2020-06-15")
            crash_date = st.date_input("Crash date", value=sample_date.date())
        with d_col2:
            hour_default = int(_default_numeric(ref_df["hour"]) % 24) if "hour" in ref_df.columns else 12
            hour = st.slider("Hour (0–23)", min_value=0, max_value=23, value=hour_default)

        st.markdown("**Crash / context (numeric)**")
        n_grid = 3
        row_blocks: list | None = None
        calc_row: dict = {
            "month_of_date": pd.Timestamp(crash_date),
            "hour": int(hour),
        }
        for i, col in enumerate(_CALC_NUMERIC_COLS):
            if col not in ref_df.columns:
                default = 0.0
            else:
                default = _default_numeric(ref_df[col])
            if i % n_grid == 0:
                row_blocks = st.columns(n_grid)
            assert row_blocks is not None
            with row_blocks[i % n_grid]:
                if col in (
                    "young_driver_present",
                    "motorcycles_present",
                    "trucks_present",
                    "alcohol_involved",
                ):
                    idx = int(min(1, max(0, round(default))))
                    calc_row[col] = st.selectbox(
                        col,
                        options=[0, 1],
                        index=idx,
                        key=f"calc_{col}",
                    )
                else:
                    calc_row[col] = st.number_input(
                        col,
                        value=float(default),
                        format="%.6f",
                        key=f"calc_{col}",
                    )

        st.markdown("**Road / environment (categorical)**")
        cat_cols = st.columns(2)
        for j, cat in enumerate(CATEGORICAL_COLS_PREPROCESS):
            with cat_cols[j % 2]:
                if cat in ref_df.columns:
                    opts = sorted(ref_df[cat].dropna().astype(str).unique().tolist())
                    options = ["<MISSING>"] + opts
                    calc_row[cat] = st.selectbox(
                        cat,
                        options=options,
                        index=0,
                        key=f"calc_cat_{cat}",
                    )
                else:
                    calc_row[cat] = st.text_input(cat, value="<MISSING>", key=f"calc_cat_{cat}")

        threshold = st.slider("Decision threshold (P(fatal))", 0.0, 1.0, 0.5, 0.01)

        if st.button("Predict", type="primary", key="calc_predict"):
            pred, proba = predict_fatal_crash(
                ev, pd.DataFrame([calc_row]), threshold=threshold
            )
            label = "Fatal crash (predicted)" if pred == 1 else "Not fatal (predicted)"
            st.success(label)
            st.metric("P(fatal)", f"{proba:.4f}")
            st.caption(
                f"At threshold {threshold:.2f}, class is {'fatal' if pred == 1 else 'non-fatal'}."
            )


if __name__ == "__main__":
    main()
