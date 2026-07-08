"""
app.py
------
Streamlit UI: file upload, cleaning options, ML-based imputation and
outlier detection, before/after data-quality dashboard, benchmark
evaluation against baselines, EDA report, and download of the processed
dataset.

This mirrors the six-stage pipeline in the project proposal (Section 3.7):
Upload -> Validate -> Clean -> [Feature Select -> ML Impute] -> Detect
Outliers (Isolation Forest) -> EDA -> Export.

Run with:
    streamlit run app.py
"""

from __future__ import annotations

import io

import pandas as pd
import streamlit as st

import eda
import processing
from processing import DataValidationError, FileSecurityError

st.set_page_config(page_title="Data Cleaning & Imputation Studio", layout="wide")


# --------------------------------------------------------------------------
# Session state helpers
# --------------------------------------------------------------------------

def _init_state() -> None:
    defaults = {
        "raw_df": None,
        "cleaned_df": None,
        "imputed_df": None,
        "file_name": None,
        "impute_diagnostics": None,
        "outlier_mask": None,
        "stage_timer": processing.StageTimer(),
        "usability_responses": [],
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


def _reset_downstream(stage: str) -> None:
    """Clear anything downstream of `stage` so stale results are never shown."""
    order = ["raw_df", "cleaned_df", "imputed_df"]
    idx = order.index(stage)
    for key in order[idx + 1 :]:
        st.session_state[key] = None
    if stage in ("raw_df", "cleaned_df"):
        st.session_state["impute_diagnostics"] = None


# --------------------------------------------------------------------------
# Sidebar: upload + options
# --------------------------------------------------------------------------

def render_sidebar() -> dict:
    st.sidebar.header("1. Upload data")
    uploaded_file = st.sidebar.file_uploader(
        "Excel or CSV file", type=["csv", "xlsx", "xls"], accept_multiple_files=False
    )

    st.sidebar.header("2. Cleaning options")
    drop_empty_columns = st.sidebar.checkbox("Drop fully-empty columns", value=True)
    drop_duplicate_rows = st.sidebar.checkbox("Drop duplicate rows", value=True)
    strip_whitespace = st.sidebar.checkbox("Strip whitespace / normalize text", value=True)
    coerce_numeric = st.sidebar.checkbox("Coerce numeric-looking text columns", value=True)

    st.sidebar.header("3. Imputation")
    method_labels = {
        "ml_chained": "ML Chained: Random Forest (recommended)",
        "iterative_rf": "Random Forest Iterative (numeric only)",
        "knn": "K-Nearest Neighbors (ML)",
        "drop_rows": "Drop rows with missing values",
    }
    method_key = st.sidebar.selectbox(
        "Imputation technique",
        options=list(method_labels.keys()),
        format_func=lambda k: method_labels[k],
        index=0,
    )
    if method_key == "ml_chained":
        st.sidebar.caption(
            "Per-column feature selection (correlation / Cramer's V / mutual "
            "information) + chained RandomForestRegressor/Classifier, "
            "fit only on complete rows (proposal Appendix D)."
        )

    knn_k, rf_estimators = 5, 100
    if method_key == "knn":
        knn_k = st.sidebar.slider("KNN neighbors", min_value=2, max_value=20, value=5)
    elif method_key in ("iterative_rf", "ml_chained"):
        rf_estimators = st.sidebar.slider(
            "Random Forest trees", min_value=10, max_value=300, value=100, step=10
        )

    st.sidebar.header("4. Outlier detection")
    outlier_labels = {
        "isolation_forest": "Isolation Forest (adaptive, recommended)",
        "iqr": "IQR (fixed threshold)",
        "zscore": "Z-score (fixed threshold)",
    }
    outlier_method = st.sidebar.radio(
        "Method", options=list(outlier_labels.keys()), format_func=lambda k: outlier_labels[k]
    )

    return {
        "uploaded_file": uploaded_file,
        "drop_empty_columns": drop_empty_columns,
        "drop_duplicate_rows": drop_duplicate_rows,
        "strip_whitespace": strip_whitespace,
        "coerce_numeric": coerce_numeric,
        "method_key": method_key,
        "knn_k": knn_k,
        "rf_estimators": rf_estimators,
        "outlier_method": outlier_method,
    }


# --------------------------------------------------------------------------
# Main sections
# --------------------------------------------------------------------------

def handle_upload(options: dict) -> None:
    uploaded_file = options["uploaded_file"]
    if uploaded_file is None:
        return

    is_new_file = uploaded_file.name != st.session_state.get("file_name")
    if is_new_file:
        try:
            with st.session_state["stage_timer"].stage("upload_and_validate"):
                df = processing.load_data(uploaded_file)
        except (FileSecurityError, DataValidationError) as exc:
            st.error(f"Upload rejected: {exc}")
            return

        st.session_state["raw_df"] = df
        st.session_state["file_name"] = uploaded_file.name
        _reset_downstream("raw_df")
        st.success(f"Loaded '{uploaded_file.name}' — {df.shape[0]} rows x {df.shape[1]} columns.")


def render_preview_and_validation() -> None:
    df = st.session_state["raw_df"]
    if df is None:
        st.info("Upload a CSV or Excel file from the sidebar to get started.")
        return

    st.subheader("Raw Data Preview")
    st.dataframe(df.head(50), width='stretch')

    report = processing.validate_dataframe(df)
    with st.expander("Validation report", expanded=not report.is_valid):
        st.write(f"Rows: {report.n_rows} | Columns: {report.n_cols}")
        if report.issues:
            for issue in report.issues:
                st.warning(issue)
        else:
            st.success("No structural issues detected.")


def render_cleaning_tab(options: dict) -> None:
    raw_df = st.session_state["raw_df"]
    if raw_df is None:
        st.info("No data loaded yet.")
        return

    if st.button("Run cleaning", type="primary"):
        with st.session_state["stage_timer"].stage("cleaning"):
            cleaned = processing.clean_data(
                raw_df,
                drop_empty_columns=options["drop_empty_columns"],
                drop_duplicate_rows=options["drop_duplicate_rows"],
                strip_whitespace=options["strip_whitespace"],
                coerce_numeric_strings=options["coerce_numeric"],
            )
        st.session_state["cleaned_df"] = cleaned
        _reset_downstream("cleaned_df")

    cleaned_df = st.session_state["cleaned_df"]
    if cleaned_df is not None:
        st.success(f"Cleaned shape: {cleaned_df.shape[0]} rows x {cleaned_df.shape[1]} columns")
        st.dataframe(cleaned_df.head(50), width='stretch')

        st.markdown("**Missingness summary**")
        st.dataframe(processing.missingness_summary(cleaned_df), width='stretch')

        with st.session_state["stage_timer"].stage("outlier_detection"):
            outlier_mask = processing.detect_outliers(cleaned_df, method=options["outlier_method"])
        st.session_state["outlier_mask"] = outlier_mask
        if not outlier_mask.empty:
            if options["outlier_method"] == "isolation_forest":
                n_flagged = int(outlier_mask.any(axis=1).sum())
                st.markdown("**Outliers detected** (Isolation Forest — row-level, multivariate)")
                if n_flagged:
                    st.info(f"{n_flagged} row(s) flagged as anomalous across the numeric features jointly.")
                    scores = processing.outlier_anomaly_scores(cleaned_df)
                    flagged_idx = outlier_mask.any(axis=1)
                    preview = cleaned_df.loc[flagged_idx].copy()
                    preview.insert(0, "anomaly_score", scores.loc[flagged_idx].round(3))
                    st.dataframe(preview.sort_values("anomaly_score").head(50), width='stretch')
                else:
                    st.info("No anomalous rows detected.")
            else:
                outlier_counts = outlier_mask.sum().sort_values(ascending=False)
                outlier_counts = outlier_counts[outlier_counts > 0]
                if not outlier_counts.empty:
                    st.markdown("**Outliers detected per column** (" + options["outlier_method"] + ")")
                    st.dataframe(outlier_counts.rename("outlier_count"), width='stretch')
                else:
                    st.info("No outliers detected with the current method/threshold.")


def render_imputation_tab(options: dict) -> None:
    cleaned_df = st.session_state["cleaned_df"]
    if cleaned_df is None:
        st.info("Run cleaning first.")
        return

    if st.button("Run imputation", type="primary"):
        diagnostics: dict = {}
        with st.spinner("Imputing missing values..."):
            with st.session_state["stage_timer"].stage("imputation"):
                imputed = processing.impute_missing(
                    cleaned_df,
                    method=options["method_key"],
                    n_neighbors=options["knn_k"],
                    rf_estimators=options["rf_estimators"],
                    diagnostics=diagnostics,
                )
                imputed = processing.move_unmatched_ids_to_bottom(imputed, diagnostics)
        st.session_state["imputed_df"] = imputed
        st.session_state["impute_diagnostics"] = diagnostics

    imputed_df = st.session_state["imputed_df"]
    if imputed_df is not None:
        st.success(f"Imputed shape: {imputed_df.shape[0]} rows x {imputed_df.shape[1]} columns")
        st.dataframe(imputed_df.head(50), width='stretch')
        remaining_missing = int(imputed_df.isna().sum().sum())
        if remaining_missing:
            st.warning(f"{remaining_missing} missing values remain (likely in non-numeric columns).")
        else:
            st.success("No missing values remain.")

        diagnostics = st.session_state.get("impute_diagnostics") or {}

        id_columns = diagnostics.get("id_columns")
        id_missing_mask = diagnostics.get("id_missing_mask")
        if id_columns:
            n_unknown = int(id_missing_mask.sum()) if id_missing_mask is not None else 0
            st.info(
                f"Identifier column(s) {id_columns} are excluded from ML prediction (their values "
                "carry no generalizable signal). "
                + (
                    f"{n_unknown} row(s) had a missing identifier - labelled 'unknown' and moved "
                    "to the bottom of the dataset, while every other predictable column in those "
                    "rows was still imputed normally."
                    if n_unknown
                    else "No missing identifiers were found in this dataset."
                )
            )

        selection_log = diagnostics.get("selection_log")
        if selection_log:
            with st.expander("Stage 2: feature selection detail (ML Chained)"):
                target_options = diagnostics.get("imputation_order", list(selection_log.keys()))
                target = st.selectbox("Column imputed", options=target_options, key="fs_target_select")
                fs_result = selection_log.get(target)
                if fs_result is not None:
                    st.caption(
                        f"Selected predictors: {', '.join(fs_result.selected_predictors) or 'none'}"
                    )
                    fig = eda.feature_relevance_chart(
                        fs_result.scores, target, processing.FEATURE_RELEVANCE_THRESHOLD
                    )
                    st.plotly_chart(fig, width='stretch')

        csv_bytes = imputed_df.to_csv(index=False).encode("utf-8")
        excel_buffer = io.BytesIO()
        with pd.ExcelWriter(excel_buffer, engine="openpyxl") as writer:
            imputed_df.to_excel(writer, index=False, sheet_name="processed_data")

        dl1, dl2, dl3 = st.columns(3)
        with dl1:
            st.download_button(
                "Download processed CSV",
                data=csv_bytes,
                file_name="processed_data.csv",
                mime="text/csv",
            )
        with dl2:
            st.download_button(
                "Download processed Excel",
                data=excel_buffer.getvalue(),
                file_name="processed_data.xlsx",
                mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            )
        with dl3:
            if diagnostics.get("trained_models"):
                try:
                    model_bytes = processing.export_models_bytes(diagnostics)
                    st.download_button(
                        "Download trained models (.joblib)",
                        data=model_bytes,
                        file_name="ml_chained_models.joblib",
                        mime="application/octet-stream",
                        help="Per-column RandomForestRegressor/Classifier models plus fitted "
                        "encoders/scalers, for reuse or technical evaluation (proposal Deliverables).",
                    )
                except DataValidationError:
                    pass


def render_quality_dashboard_tab() -> None:
    raw_df = st.session_state["raw_df"]
    if raw_df is None:
        st.info("Upload data to see the before/after data quality dashboard.")
        return

    final_df = (
        st.session_state["imputed_df"]
        if st.session_state["imputed_df"] is not None
        else st.session_state["cleaned_df"]
    )
    if final_df is None:
        st.info("Run cleaning (and optionally imputation) to compare data quality before vs. after.")
        return

    comparison = processing.compare_data_quality(raw_df, final_df)
    st.markdown("**Completeness, uniqueness, and consistency — raw data vs. processed data**")
    st.dataframe(
        comparison.assign(
            before=lambda d: (d["before"] * 100).round(2),
            after=lambda d: (d["after"] * 100).round(2),
            improvement=lambda d: (d["improvement"] * 100).round(2),
        ),
        width='stretch',
    )
    fig = eda.data_quality_comparison_chart(comparison)
    st.plotly_chart(fig, width='stretch')

    st.markdown("**Cleaning impact rates** (proposal Section 3.9: missing value reduction rate, duplicate removal rate, outlier detection rate)")
    impact = processing.cleaning_impact_summary(
        raw_df,
        cleaned_df=st.session_state["cleaned_df"],
        imputed_df=st.session_state["imputed_df"],
        outlier_mask=st.session_state.get("outlier_mask"),
    )
    r1, r2, r3 = st.columns(3)
    r1.metric("Missing value reduction rate", f"{impact['missing_value_reduction_rate'] * 100:.1f}%")
    r2.metric("Duplicate removal rate", f"{impact['duplicate_removal_rate'] * 100:.1f}%")
    r3.metric("Outlier detection rate", f"{impact['outlier_detection_rate'] * 100:.1f}%")
    st.caption(
        f"Raw missing cells: {impact['raw_missing_cells']} → {impact['final_missing_cells']} remaining. "
        f"Raw duplicate rows: {impact['raw_duplicate_rows']} → {impact['cleaned_duplicate_rows']} remaining."
    )

    st.markdown("**Processing time efficiency** (proposal Section 3.14)")
    timer_df = st.session_state["stage_timer"].as_dataframe()
    if not timer_df.empty:
        st.dataframe(timer_df, width='stretch')
        st.caption(f"Total measured time: {timer_df['seconds'].sum():.3f}s across {final_df.shape[0]} rows.")
    else:
        st.info("Run the pipeline (upload, cleaning, imputation) to populate stage timings.")


def render_benchmark_tab(options: dict) -> None:
    cleaned_df = st.session_state["cleaned_df"]
    if cleaned_df is None:
        st.info("Run cleaning first — benchmarking needs a cleaned dataset to inject synthetic ground truth into.")
        return

    st.caption(
        "Simulated-ground-truth evaluation (proposal Section 3.9, Track 1): known values are "
        "masked or synthetic outliers are injected at known positions, then the proposed method "
        "is scored against a baseline using the metrics defined in Section 3.14."
    )

    col1, col2 = st.columns(2)

    with col1:
        st.subheader("Imputation: RMSE / Accuracy vs. baseline")
        missing_rate = st.slider("Simulated missing rate", 0.05, 0.4, 0.15, 0.05, key="bench_missing_rate")
        baseline_choice = st.selectbox("Baseline method", ["knn", "iterative_rf"], key="bench_impute_baseline")
        if st.button("Run imputation benchmark"):
            try:
                with st.spinner("Masking known values and comparing methods..."):
                    result = processing.evaluate_imputation(
                        cleaned_df,
                        method="ml_chained",
                        baseline=baseline_choice,
                        missing_rate=missing_rate,
                        rf_estimators=options["rf_estimators"],
                    )
                proposed, baseline_scores = result["proposed"], result["baseline_scores"]
                m1, m2 = st.columns(2)
                m1.metric("ML Chained RMSE", f"{proposed['rmse_mean']:.3f}" if proposed["rmse_mean"] is not None else "n/a")
                m2.metric(f"{baseline_choice} RMSE", f"{baseline_scores['rmse_mean']:.3f}" if baseline_scores["rmse_mean"] is not None else "n/a")
                m3, m4 = st.columns(2)
                m3.metric("ML Chained accuracy", f"{proposed['accuracy_mean']:.3f}" if proposed["accuracy_mean"] is not None else "n/a")
                m4.metric(f"{baseline_choice} accuracy", f"{baseline_scores['accuracy_mean']:.3f}" if baseline_scores["accuracy_mean"] is not None else "n/a")
                fig = eda.benchmark_comparison_chart(
                    proposed, baseline_scores, "ML Chained", baseline_choice, ["rmse_mean", "accuracy_mean"]
                )
                st.plotly_chart(fig, width='stretch')
            except DataValidationError as exc:
                st.error(str(exc))

    with col2:
        st.subheader("Outlier detection: Precision / Recall / F1 vs. IQR")
        contamination_rate = st.slider("Synthetic outlier rate", 0.02, 0.2, 0.05, 0.01, key="bench_contam_rate")
        if st.button("Run outlier-detection benchmark"):
            try:
                with st.spinner("Injecting synthetic outliers and comparing methods..."):
                    result = processing.evaluate_outlier_detection(
                        cleaned_df, method="isolation_forest", baseline="iqr", contamination_rate=contamination_rate
                    )
                proposed, baseline_scores = result["proposed"], result["baseline_scores"]
                st.caption(f"{result['n_injected_outliers']} synthetic outlier(s) injected at known positions.")
                m1, m2, m3 = st.columns(3)
                m1.metric("Isolation Forest precision", f"{proposed['precision']:.3f}")
                m2.metric("Isolation Forest recall", f"{proposed['recall']:.3f}")
                m3.metric("Isolation Forest F1", f"{proposed['f1']:.3f}")
                b1, b2, b3 = st.columns(3)
                b1.metric("IQR precision", f"{baseline_scores['precision']:.3f}")
                b2.metric("IQR recall", f"{baseline_scores['recall']:.3f}")
                b3.metric("IQR F1", f"{baseline_scores['f1']:.3f}")
                fig = eda.benchmark_comparison_chart(
                    proposed, baseline_scores, "Isolation Forest", "IQR", ["precision", "recall", "f1"]
                )
                st.plotly_chart(fig, width='stretch')
            except DataValidationError as exc:
                st.error(str(exc))


def render_eda_tab() -> None:
    df = None
    for key in ("imputed_df", "cleaned_df", "raw_df"):
        if st.session_state.get(key) is not None:
            df = st.session_state[key]
            break
    if df is None:
        st.info("Upload data to see EDA visualizations.")
        return

    st.caption(
        "EDA runs on the most processed version of your data available "
        "(imputed > cleaned > raw)."
    )

    report = eda.generate_full_report(df)

    st.subheader("Summary Statistics")
    st.dataframe(report["summary_statistics"], width='stretch')

    col1, col2 = st.columns(2)
    with col1:
        st.plotly_chart(report["missing_bar"], width='stretch')
    with col2:
        st.plotly_chart(report["correlation_heatmap"], width='stretch')

    st.plotly_chart(report["missing_heatmap"], width='stretch')
    st.plotly_chart(report["distributions"], width='stretch')
    st.plotly_chart(report["boxplots"], width='stretch')

    cat_figs = report["categorical_frequencies"]
    if cat_figs:
        st.subheader("Categorical Column Frequencies")
        for fig in cat_figs:
            st.plotly_chart(fig, width='stretch')

    st.divider()
    st.caption(
        "The dashboard above is interactive (Plotly). For a portable, static report built with "
        "the Matplotlib/Seaborn stack named in the proposal's technology table, download below."
    )
    if st.button("Generate static EDA report (PNG)"):
        with st.spinner("Rendering static Matplotlib/Seaborn report..."):
            png_bytes = eda.generate_static_eda_report(df)
        st.download_button(
            "Download static EDA report",
            data=png_bytes,
            file_name="eda_report.png",
            mime="image/png",
        )


# --------------------------------------------------------------------------
# App entry point
# --------------------------------------------------------------------------

def render_usability_tab() -> None:
    st.caption(
        "Usability evaluation (proposal Section 3.9 / 3.14): a Likert-scale (1-5) questionnaire "
        "covering ease of use, interface clarity, confidence in results, and overall satisfaction. "
        "Target: at least 15 respondents with a mean score of 4.0 or higher. Responses are kept "
        "in-memory for this session only, per the proposal's ethical considerations (Section 3.12)."
    )

    with st.form("usability_form", clear_on_submit=True):
        ease_of_use = st.slider("Ease of use", 1, 5, 4)
        interface_clarity = st.slider("Interface clarity", 1, 5, 4)
        confidence_in_results = st.slider("Confidence in results", 1, 5, 4)
        overall_satisfaction = st.slider("Overall satisfaction", 1, 5, 4)
        submitted = st.form_submit_button("Submit feedback")
        if submitted:
            st.session_state["usability_responses"].append(
                {
                    "ease_of_use": ease_of_use,
                    "interface_clarity": interface_clarity,
                    "confidence_in_results": confidence_in_results,
                    "overall_satisfaction": overall_satisfaction,
                }
            )
            st.success("Thank you — your feedback has been recorded for this session.")

    responses = st.session_state["usability_responses"]
    summary = processing.usability_summary(responses)

    st.markdown("**Aggregate results**")
    c1, c2, c3 = st.columns(3)
    c1.metric("Respondents", summary["n_respondents"])
    c2.metric("Overall mean (1-5)", summary["overall_mean"] if summary["overall_mean"] is not None else "n/a")
    c3.metric("≥15 respondents?", "Yes" if summary["meets_sample_size"] else "Not yet")

    if summary["overall_mean"] is not None:
        if summary["meets_threshold"]:
            st.success(f"Mean score {summary['overall_mean']} meets the ≥4.0 usability acceptance threshold.")
        else:
            st.warning(f"Mean score {summary['overall_mean']} is below the ≥4.0 usability acceptance threshold.")
        st.dataframe(pd.DataFrame([summary["per_question_mean"]]), width='stretch')

    if responses:
        responses_df = pd.DataFrame(responses)
        st.download_button(
            "Download usability responses (CSV)",
            data=responses_df.to_csv(index=False).encode("utf-8"),
            file_name="usability_responses.csv",
            mime="text/csv",
        )


# --------------------------------------------------------------------------
# App entry point
# --------------------------------------------------------------------------

def main() -> None:
    _init_state()
    st.title("Data Cleaning & Imputation Studio")
    st.caption(
        "Upload → Validate → Clean → Feature-Select & ML-Impute → Detect Outliers "
        "(Isolation Forest) → Explore → Benchmark → Download"
    )

    options = render_sidebar()
    handle_upload(options)

    tab_preview, tab_clean, tab_impute, tab_quality, tab_benchmark, tab_eda, tab_usability = st.tabs(
        [
            "Preview & Validation",
            "Cleaning",
            "Imputation",
            "Data Quality Dashboard",
            "Benchmark & Evaluation",
            "EDA Report",
            "Usability Feedback",
        ]
    )
    with tab_preview:
        render_preview_and_validation()
    with tab_clean:
        render_cleaning_tab(options)
    with tab_impute:
        render_imputation_tab(options)
    with tab_quality:
        render_quality_dashboard_tab()
    with tab_benchmark:
        render_benchmark_tab(options)
    with tab_eda:
        render_eda_tab()
    with tab_usability:
        render_usability_tab()


if __name__ == "__main__":
    main()
