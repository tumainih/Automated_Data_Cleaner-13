"""
eda.py
------
Exploratory Data Analysis utilities. Produces summary tables and Plotly
figures for the interactive Streamlit dashboard, plus a static
Matplotlib/Seaborn report for download (proposal Table 1 lists Matplotlib
and Seaborn as the visualization stack; Plotly is used in-app for
interactivity, and the static report below produces a downloadable
artifact using the exact libraries named in the proposal). Kept separate
from processing.py so that EDA (read-only, descriptive) is never
accidentally mixed with cleaning/imputation (which mutate data).
"""

from __future__ import annotations

import io

import matplotlib
matplotlib.use("Agg")  # headless rendering for Streamlit / server contexts
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import seaborn as sns
from plotly.subplots import make_subplots


def summary_statistics(df: pd.DataFrame) -> pd.DataFrame:
    """Return describe() for numeric and categorical columns combined, transposed for readability."""
    if df.empty:
        return pd.DataFrame()
    desc = df.describe(include="all").transpose()
    desc["dtype"] = df.dtypes.astype(str)
    desc["n_unique"] = df.nunique()
    desc["n_missing"] = df.isna().sum()
    return desc


def missing_value_heatmap(df: pd.DataFrame) -> go.Figure:
    """Heatmap showing the location of missing values across the dataset."""
    mask = df.isna().astype(int)
    fig = px.imshow(
        mask.T,
        aspect="auto",
        color_continuous_scale=["#eef2f7", "#d64545"],
        labels=dict(x="Row index", y="Column", color="Missing"),
        title="Missing Value Map (red = missing)",
    )
    fig.update_coloraxes(showscale=False)
    return fig


def missing_value_bar(df: pd.DataFrame) -> go.Figure:
    """Bar chart of missing-value percentage per column."""
    pct = (df.isna().mean() * 100).sort_values(ascending=False)
    pct = pct[pct > 0]
    if pct.empty:
        fig = go.Figure()
        fig.update_layout(title="No missing values detected")
        return fig
    fig = px.bar(
        x=pct.values,
        y=pct.index,
        orientation="h",
        labels={"x": "% missing", "y": "Column"},
        title="Missing Values by Column (%)",
    )
    fig.update_layout(yaxis={"categoryorder": "total ascending"})
    return fig


def correlation_heatmap(df: pd.DataFrame) -> go.Figure:
    """Correlation matrix (Pearson) for numeric columns only."""
    numeric_df = df.select_dtypes(include=np.number)
    if numeric_df.shape[1] < 2:
        fig = go.Figure()
        fig.update_layout(title="Not enough numeric columns for a correlation matrix")
        return fig
    corr = numeric_df.corr(numeric_only=True)
    fig = px.imshow(
        corr,
        text_auto=".2f",
        color_continuous_scale="RdBu_r",
        zmin=-1,
        zmax=1,
        title="Correlation Matrix",
    )
    return fig


def distribution_grid(df: pd.DataFrame, max_cols: int = 12) -> go.Figure:
    """Grid of histograms for numeric columns (capped at max_cols to keep the report light)."""
    numeric_cols = df.select_dtypes(include=np.number).columns.tolist()[:max_cols]
    if not numeric_cols:
        fig = go.Figure()
        fig.update_layout(title="No numeric columns to plot")
        return fig

    n = len(numeric_cols)
    n_cols = min(3, n)
    n_rows = int(np.ceil(n / n_cols))
    fig = make_subplots(rows=n_rows, cols=n_cols, subplot_titles=numeric_cols)

    for i, col in enumerate(numeric_cols):
        row, col_idx = divmod(i, n_cols)
        fig.add_trace(
            go.Histogram(x=df[col].dropna(), name=col, showlegend=False),
            row=row + 1,
            col=col_idx + 1,
        )

    fig.update_layout(
        height=280 * n_rows, title_text="Distributions of Numeric Columns", showlegend=False
    )
    return fig


def boxplot_grid(df: pd.DataFrame, max_cols: int = 12) -> go.Figure:
    """Grid of boxplots for numeric columns, useful for spotting outliers visually."""
    numeric_cols = df.select_dtypes(include=np.number).columns.tolist()[:max_cols]
    if not numeric_cols:
        fig = go.Figure()
        fig.update_layout(title="No numeric columns to plot")
        return fig

    n = len(numeric_cols)
    n_cols = min(3, n)
    n_rows = int(np.ceil(n / n_cols))
    fig = make_subplots(rows=n_rows, cols=n_cols, subplot_titles=numeric_cols)

    for i, col in enumerate(numeric_cols):
        row, col_idx = divmod(i, n_cols)
        fig.add_trace(
            go.Box(y=df[col].dropna(), name=col, showlegend=False),
            row=row + 1,
            col=col_idx + 1,
        )

    fig.update_layout(
        height=280 * n_rows, title_text="Boxplots of Numeric Columns (Outlier Check)", showlegend=False
    )
    return fig


def categorical_frequency_plots(df: pd.DataFrame, max_cols: int = 6, top_n: int = 10) -> list[go.Figure]:
    """One bar chart per categorical column showing the top_n most frequent categories."""
    cat_cols = df.select_dtypes(include=["object", "category"]).columns.tolist()[:max_cols]
    figs = []
    for col in cat_cols:
        counts = df[col].value_counts(dropna=True).head(top_n)
        if counts.empty:
            continue
        fig = px.bar(
            x=counts.values,
            y=counts.index.astype(str),
            orientation="h",
            labels={"x": "Count", "y": col},
            title=f"Top categories: {col}",
        )
        fig.update_layout(yaxis={"categoryorder": "total ascending"})
        figs.append(fig)
    return figs


def generate_static_eda_report(df: pd.DataFrame, max_numeric: int = 6) -> bytes:
    """
    Render a static, downloadable multi-panel EDA report using Matplotlib
    and Seaborn (the visualization stack named in proposal Table 1), as a
    PNG image. This complements the interactive Plotly dashboard by giving
    the "EDA reports including... visualizations" deliverable a portable,
    non-interactive artifact.

    Panels: missingness bar, correlation heatmap, and histograms for up to
    `max_numeric` numeric columns.
    """
    sns.set_theme(style="whitegrid")
    numeric_df = df.select_dtypes(include=np.number)
    numeric_cols = numeric_df.columns.tolist()[:max_numeric]
    n_hist = len(numeric_cols)
    n_hist_rows = int(np.ceil(n_hist / 3)) if n_hist else 0

    total_rows = 2 + n_hist_rows
    fig = plt.figure(figsize=(14, 4 * total_rows))
    gs = fig.add_gridspec(total_rows, 3)

    # Panel 1: missingness by column
    ax1 = fig.add_subplot(gs[0, :])
    pct_missing = (df.isna().mean() * 100).sort_values(ascending=False)
    pct_missing = pct_missing[pct_missing > 0]
    if not pct_missing.empty:
        sns.barplot(x=pct_missing.values, y=pct_missing.index, ax=ax1, color="#4c72b0")
        ax1.set_title("Missing Values by Column (%)")
        ax1.set_xlabel("% missing")
    else:
        ax1.text(0.5, 0.5, "No missing values detected", ha="center", va="center")
        ax1.set_axis_off()

    # Panel 2: correlation heatmap
    ax2 = fig.add_subplot(gs[1, :])
    if numeric_df.shape[1] >= 2:
        corr = numeric_df.corr(numeric_only=True)
        sns.heatmap(corr, annot=True, fmt=".2f", cmap="RdBu_r", vmin=-1, vmax=1, ax=ax2)
        ax2.set_title("Correlation Matrix")
    else:
        ax2.text(0.5, 0.5, "Not enough numeric columns for a correlation matrix", ha="center", va="center")
        ax2.set_axis_off()

    # Panels 3+: histograms
    for i, col in enumerate(numeric_cols):
        row, col_idx = divmod(i, 3)
        ax = fig.add_subplot(gs[2 + row, col_idx])
        sns.histplot(numeric_df[col].dropna(), ax=ax, color="#55a868", kde=True)
        ax.set_title(f"Distribution: {col}")

    fig.tight_layout()
    buffer = io.BytesIO()
    fig.savefig(buffer, format="png", dpi=150)
    plt.close(fig)
    return buffer.getvalue()


def data_quality_comparison_chart(comparison_df: pd.DataFrame) -> go.Figure:
    """Grouped bar chart of before/after data quality metrics."""
    if comparison_df is None or comparison_df.empty:
        fig = go.Figure()
        fig.update_layout(title="No data quality comparison available")
        return fig
    fig = go.Figure()
    fig.add_trace(go.Bar(x=comparison_df["metric"], y=comparison_df["before"] * 100, name="Before"))
    fig.add_trace(go.Bar(x=comparison_df["metric"], y=comparison_df["after"] * 100, name="After"))
    fig.update_layout(
        barmode="group",
        title="Data Quality: Before vs. After Processing",
        yaxis_title="Score (%)",
        yaxis_range=[0, 105],
    )
    return fig


def feature_relevance_chart(scores: dict, target: str, threshold: float) -> go.Figure:
    """Bar chart of predictor relevance scores for an imputation target (Stage 2 transparency)."""
    if not scores:
        fig = go.Figure()
        fig.update_layout(title="No predictor scores available")
        return fig
    items = sorted(scores.items(), key=lambda kv: abs(kv[1]), reverse=True)
    names = [k for k, _ in items]
    values = [v for _, v in items]
    colors = ["#2f6f4f" if abs(v) >= threshold else "#c9ccd1" for v in values]
    fig = go.Figure(go.Bar(x=values, y=names, orientation="h", marker_color=colors))
    fig.add_vline(x=threshold, line_dash="dash", line_color="#d64545")
    fig.add_vline(x=-threshold, line_dash="dash", line_color="#d64545")
    fig.update_layout(
        title=f"Predictor Relevance for '{target}' (green = selected, dashed = threshold)",
        xaxis_title="Relevance score (Pearson r / Cramer's V / mutual information)",
        yaxis={"categoryorder": "total ascending"},
    )
    return fig


def benchmark_comparison_chart(
    proposed: dict, baseline: dict, proposed_label: str, baseline_label: str, metric_keys: list
) -> go.Figure:
    """Grouped bar chart comparing a proposed method against a baseline across scalar metrics."""
    metrics = [m for m in metric_keys if proposed.get(m) is not None and baseline.get(m) is not None]
    if not metrics:
        fig = go.Figure()
        fig.update_layout(title="No comparable metrics available")
        return fig
    fig = go.Figure()
    fig.add_trace(go.Bar(x=metrics, y=[proposed[m] for m in metrics], name=proposed_label))
    fig.add_trace(go.Bar(x=metrics, y=[baseline[m] for m in metrics], name=baseline_label))
    fig.update_layout(barmode="group", title="Proposed Method vs. Baseline", yaxis_title="Score")
    return fig


def generate_full_report(df: pd.DataFrame) -> dict:
    """
    Build the full set of EDA artifacts in one call, so app.py can render
    them without re-deriving anything.

    Returns a dict of {section_name: figure_or_dataframe}.
    """
    return {
        "summary_statistics": summary_statistics(df),
        "missing_bar": missing_value_bar(df),
        "missing_heatmap": missing_value_heatmap(df),
        "correlation_heatmap": correlation_heatmap(df),
        "distributions": distribution_grid(df),
        "boxplots": boxplot_grid(df),
        "categorical_frequencies": categorical_frequency_plots(df),
    }
