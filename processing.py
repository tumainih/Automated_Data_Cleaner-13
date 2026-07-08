"""
processing.py
-------------
Core data-processing utilities: secure file loading, validation,
cleaning, outlier detection, ML-based imputation, and quantitative
evaluation/benchmarking.

This module implements the six-stage pipeline described in the project
proposal (Section 3.7) and the imputation algorithm in Appendix D:

    Stage 1 - Structural validation      -> validate_dataframe()
    Stage 2 - Feature selection          -> select_relevant_features()
    Stage 3 - Data partitioning          -> handled inside impute_ml_chained()
    Stage 4 - Encoding & scaling         -> handled inside impute_ml_chained()
    Stage 5 - ML imputation (chained)    -> impute_ml_chained()
    Stage 6 - Outlier detection          -> detect_outliers(method="isolation_forest")

Design notes:
- All functions are pure where possible (take a DataFrame, return a DataFrame)
  so they are easy to test and to call from Streamlit callbacks.
- No use of eval/exec/pickle on user-supplied data — file loading only
  ever goes through pandas' csv/excel readers with strict engine choices.
- Every public function validates its inputs and raises informative
  exceptions rather than failing silently.
"""

from __future__ import annotations

import io
import logging
import re
import time
from dataclasses import dataclass, field
from typing import Literal

import joblib
import numpy as np
import pandas as pd
from sklearn.experimental import enable_iterative_imputer  # noqa: F401  (required to unlock IterativeImputer)
from sklearn.impute import IterativeImputer, KNNImputer, SimpleImputer
from sklearn.ensemble import IsolationForest, RandomForestClassifier, RandomForestRegressor
from sklearn.feature_selection import mutual_info_classif, mutual_info_regression
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler
from sklearn.metrics import accuracy_score, f1_score, mean_squared_error, precision_score, recall_score

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO)

# --------------------------------------------------------------------------
# Constants / security limits
# --------------------------------------------------------------------------

ALLOWED_EXTENSIONS = {".csv", ".xlsx", ".xls"}
MAX_FILE_SIZE_MB = 200
MAX_ROWS_LOADED = 1_000_000  # guard against accidental memory exhaustion

ImputationMethod = Literal["knn", "iterative_rf", "ml_chained", "drop_rows"]
OutlierMethod = Literal["iqr", "zscore", "isolation_forest"]

# Minimum absolute relevance score (Pearson r, Cramer's V, or normalized
# mutual information) a candidate predictor must clear to be selected in
# Stage 2 (proposal Section 3.7 / 3.8). Falls back to "use everything" if no
# predictor clears the bar, so imputation is never starved of features.
FEATURE_RELEVANCE_THRESHOLD = 0.05

# Stage 4 (proposal Section 3.7): categorical predictors are One-Hot encoded
# below this cardinality; above it, Ordinal encoding is used instead to avoid
# a dimensionality explosion from high-cardinality columns.
ONEHOT_CARDINALITY_LIMIT = 10

# Stage 1 (Structural Validation): common placeholder tokens real-world
# exports use in place of a true missing value (e.g. "--" for an unrecorded
# revenue figure, "?" for an unknown age, "N/R" for "not recorded"). These
# are normalized to NaN before anything else runs so downstream numeric
# coercion, feature selection, and imputation all see genuine missingness
# instead of a stray string.
MISSING_VALUE_TOKENS = {
    "", "nan", "none", "null", "na", "n/a", "n.a.", "n/r", "nr",
    "--", "-", "?", "unknown", "not recorded", "not available", "missing",
}

# Column-naming heuristic (proposal Appendix D targets predictive columns;
# unique identifier columns such as "customer_id" are explicitly out of
# scope for ML-based prediction because their values are not generalizable
# across rows -- see is_id_like_column()).
_ID_NAME_PATTERN = re.compile(r"(^|_)(id|uuid|guid|identifier)($|_)", re.IGNORECASE)


class DataValidationError(Exception):
    """Raised when an uploaded dataset fails structural validation."""


class FileSecurityError(Exception):
    """Raised when an uploaded file fails security checks before parsing."""


@dataclass
class ValidationReport:
    """Structured result of validate_dataframe(), safe to render in the UI."""

    is_valid: bool
    n_rows: int = 0
    n_cols: int = 0
    n_duplicate_rows: int = 0
    empty_columns: list[str] = field(default_factory=list)
    constant_columns: list[str] = field(default_factory=list)
    mixed_type_columns: list[str] = field(default_factory=list)
    duplicate_id_columns: dict[str, int] = field(default_factory=dict)
    issues: list[str] = field(default_factory=list)


@dataclass
class FeatureSelectionResult:
    """Result of Stage 2 feature selection for a single target column."""

    target: str
    selected_predictors: list[str]
    scores: dict[str, float]  # predictor -> relevance score, for transparency in the UI


# --------------------------------------------------------------------------
# Secure file loading
# --------------------------------------------------------------------------

def load_data(uploaded_file) -> pd.DataFrame:
    """
    Safely load a CSV or Excel file from a Streamlit UploadedFile object.

    Security measures:
    - Extension is checked against an allow-list (defense in depth; content
      is still parsed by pandas' safe readers regardless of claimed type).
    - File size is capped to avoid memory-exhaustion DoS.
    - Excel files are read with openpyxl only (no macro-enabled formats,
      no external formula evaluation).
    - Row count is capped after load to avoid runaway memory use.

    Parameters
    ----------
    uploaded_file : streamlit.runtime.uploaded_file_manager.UploadedFile

    Returns
    -------
    pd.DataFrame

    Raises
    ------
    FileSecurityError, DataValidationError
    """
    if uploaded_file is None:
        raise FileSecurityError("No file was provided.")

    name = uploaded_file.name
    suffix = "." + name.rsplit(".", 1)[-1].lower() if "." in name else ""
    if suffix not in ALLOWED_EXTENSIONS:
        raise FileSecurityError(
            f"Unsupported file type '{suffix}'. Allowed types: {sorted(ALLOWED_EXTENSIONS)}"
        )

    size_mb = uploaded_file.size / (1024 * 1024)
    if size_mb > MAX_FILE_SIZE_MB:
        raise FileSecurityError(
            f"File is {size_mb:.1f} MB, which exceeds the {MAX_FILE_SIZE_MB} MB limit."
        )

    raw_bytes = uploaded_file.getvalue()
    buffer = io.BytesIO(raw_bytes)

    try:
        if suffix == ".csv":
            df = pd.read_csv(buffer, low_memory=False)
        else:
            # engine="openpyxl" avoids xlrd (which supports legacy macro formats)
            df = pd.read_excel(buffer, engine="openpyxl")
    except Exception as exc:  # pandas raises many different error types here
        raise DataValidationError(f"Could not parse file: {exc}") from exc

    if df.empty:
        raise DataValidationError("The uploaded file contains no data.")

    if len(df) > MAX_ROWS_LOADED:
        logger.warning("File exceeds %s rows; truncating.", MAX_ROWS_LOADED)
        df = df.iloc[:MAX_ROWS_LOADED].copy()

    # Normalize column names: strip whitespace, collapse duplicates safely
    df.columns = [str(c).strip() for c in df.columns]
    df = _deduplicate_columns(df)

    return df


def _deduplicate_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Rename duplicate column labels so downstream code never has ambiguous columns."""
    counts: dict[str, int] = {}
    new_cols = []
    for col in df.columns:
        if col not in counts:
            counts[col] = 0
            new_cols.append(col)
        else:
            counts[col] += 1
            new_cols.append(f"{col}_{counts[col]}")
    df.columns = new_cols
    return df


# --------------------------------------------------------------------------
# Validation  (Pipeline Stage 1 - Structural Validation)
# --------------------------------------------------------------------------

def validate_dataframe(df: pd.DataFrame) -> ValidationReport:
    """Run structural checks on a DataFrame and return a ValidationReport."""
    issues: list[str] = []

    if df is None or df.empty:
        return ValidationReport(is_valid=False, issues=["DataFrame is empty or None."])

    n_rows, n_cols = df.shape
    n_dupes = int(df.duplicated().sum())

    empty_cols = [c for c in df.columns if df[c].isna().all()]
    constant_cols = [
        c for c in df.columns if df[c].nunique(dropna=True) <= 1 and c not in empty_cols
    ]
    mixed_type_cols = [c for c in df.columns if _has_mixed_types(df[c])]

    id_like_cols = detect_id_like_columns(df)
    duplicate_id_columns: dict[str, int] = {}
    for c in id_like_cols:
        dupe_count = int(df[c].dropna().duplicated().sum())
        if dupe_count:
            duplicate_id_columns[c] = dupe_count

    if empty_cols:
        issues.append(f"{len(empty_cols)} column(s) are entirely empty: {empty_cols}")
    if constant_cols:
        issues.append(f"{len(constant_cols)} column(s) have a single constant value: {constant_cols}")
    if mixed_type_cols:
        issues.append(f"{len(mixed_type_cols)} column(s) contain mixed data types: {mixed_type_cols}")
    if n_dupes:
        issues.append(f"{n_dupes} duplicate row(s) detected.")
    for c, cnt in duplicate_id_columns.items():
        issues.append(
            f"Identifier column '{c}' has {cnt} duplicate value(s) - likely colliding "
            "records rather than true duplicate rows; review before relying on it as a key."
        )

    is_valid = n_rows > 0 and n_cols > 0
    return ValidationReport(
        is_valid=is_valid,
        n_rows=n_rows,
        n_cols=n_cols,
        n_duplicate_rows=n_dupes,
        empty_columns=empty_cols,
        constant_columns=constant_cols,
        mixed_type_columns=mixed_type_cols,
        duplicate_id_columns=duplicate_id_columns,
        issues=issues,
    )


def is_id_like_column(df: pd.DataFrame, col: str) -> bool:
    """
    Identify a column that functions as a unique record identifier (e.g.
    "customer_id", "uuid") rather than a predictable attribute.

    Detection is name-based only (a word-boundary match on id/uuid/guid/
    identifier). A cardinality-based fallback was deliberately rejected:
    on real messy exports, ordinary attributes like phone numbers, purchase
    dates, or revenue figures are *also* highly unique per row, so flagging
    on uniqueness alone misclassifies genuine predictable columns as
    identifiers. Name matching is the reliable signal.
    """
    return bool(_ID_NAME_PATTERN.search(str(col)))


def detect_id_like_columns(df: pd.DataFrame) -> list[str]:
    """Return all columns in `df` that look like unique identifiers."""
    return [c for c in df.columns if is_id_like_column(df, c)]


def _has_mixed_types(series: pd.Series) -> bool:
    """Detect whether an object-dtype column holds more than one Python type."""
    if series.dtype != object:
        return False
    non_null = series.dropna()
    if non_null.empty:
        return False
    return non_null.map(type).nunique() > 1


# --------------------------------------------------------------------------
# Cleaning
# --------------------------------------------------------------------------

def normalize_missing_tokens(df: pd.DataFrame, id_like_cols: list[str] | None = None) -> pd.DataFrame:
    """
    Convert common real-world missing-value placeholder tokens (e.g. "--",
    "?", "N/R", "n/a", "null") to a genuine NaN, so structural validation
    and every downstream stage treat them as missing rather than as a
    literal category or a value that breaks numeric coercion.

    Identifier columns are skipped here: an ID's own placeholder handling
    ("unknown" for a missing ID) is applied later in the imputation stage.
    """
    out = df.copy()
    if id_like_cols is None:
        id_like_cols = detect_id_like_columns(out)

    obj_cols = [c for c in out.select_dtypes(include=["object", "string"]).columns if c not in id_like_cols]
    for col in obj_cols:
        stripped = out[col].astype(str).str.strip()
        is_token = stripped.str.lower().isin(MISSING_VALUE_TOKENS)
        out[col] = out[col].mask(is_token & out[col].notna(), np.nan)
    return out


def clean_data(
    df: pd.DataFrame,
    drop_empty_columns: bool = True,
    drop_duplicate_rows: bool = True,
    strip_whitespace: bool = True,
    coerce_numeric_strings: bool = True,
) -> pd.DataFrame:
    """
    Apply a configurable set of cleaning steps. Order matters:
    1. Strip whitespace from string columns (so numeric coercion below works
       on values like " 42 " instead of leaving them as strings).
    2. Normalize placeholder missing-value tokens ("--", "?", "N/R", ...) to NaN.
    3. Coerce numeric-looking string columns to numeric dtype.
    4. Drop duplicate rows.
    5. Drop entirely empty columns.
    """
    out = df.copy()

    if strip_whitespace:
        obj_cols = out.select_dtypes(include=["object", "string"]).columns
        for col in obj_cols:
            out[col] = out[col].astype(str).where(out[col].notna(), out[col])
            out[col] = out[col].apply(lambda v: v.strip() if isinstance(v, str) else v)
            out[col] = out[col].replace({"": np.nan, "nan": np.nan, "None": np.nan})

    out = normalize_missing_tokens(out)

    if coerce_numeric_strings:
        for col in out.select_dtypes(include=["object", "string"]).columns:
            coerced = pd.to_numeric(out[col], errors="coerce")
            # Only adopt the coercion if it doesn't wipe out valid, non-numeric data
            non_null_original = out[col].notna().sum()
            non_null_coerced = coerced.notna().sum()
            if non_null_original > 0 and non_null_coerced / non_null_original >= 0.9:
                out[col] = coerced

    if drop_duplicate_rows:
        out = out.drop_duplicates()

    if drop_empty_columns:
        out = out.dropna(axis=1, how="all")

    return out.reset_index(drop=True)


# --------------------------------------------------------------------------
# Outlier detection  (Pipeline Stage 6 - Adaptive Outlier Detection)
# --------------------------------------------------------------------------

def detect_outliers(
    df: pd.DataFrame,
    method: OutlierMethod = "isolation_forest",
    threshold: float = 1.5,
    contamination="auto",
    random_state: int = 42,
) -> pd.DataFrame:
    """
    Flag outliers per numeric column without mutating the original data.

    Methods
    -------
    iqr / zscore : fixed-threshold statistical baselines (proposal Section
        3.9 uses these as the comparison baseline for Isolation Forest).
    isolation_forest : adaptive, ML-based outlier detection (proposal
        Section 3.7 Stage 6 / Section 3.8). Learns the isolation depth of
        each observation across all numeric columns jointly, so it captures
        multivariate anomalies that a per-column threshold would miss, and
        does not depend on a fixed statistical cutoff.

    Returns
    -------
    pd.DataFrame
        Boolean mask. For "iqr"/"zscore" the mask has one column per numeric
        feature (per-column flags). For "isolation_forest" the same shape is
        returned, but every column carries the identical row-level outlier
        flag, since Isolation Forest scores each *row* jointly across
        features rather than each column independently.
    """
    numeric_df = df.select_dtypes(include=np.number)
    if numeric_df.empty:
        return pd.DataFrame(index=df.index)

    if method == "iqr":
        q1 = numeric_df.quantile(0.25)
        q3 = numeric_df.quantile(0.75)
        iqr = q3 - q1
        lower = q1 - threshold * iqr
        upper = q3 + threshold * iqr
        mask = (numeric_df < lower) | (numeric_df > upper)

    elif method == "zscore":
        mean = numeric_df.mean()
        std = numeric_df.std().replace(0, np.nan)
        z = (numeric_df - mean) / std
        mask = z.abs() > threshold

    elif method == "isolation_forest":
        mask = _isolation_forest_mask(numeric_df, contamination=contamination, random_state=random_state)

    else:
        raise ValueError(f"Unknown outlier method: {method}")

    return mask.fillna(False)


def _isolation_forest_mask(numeric_df: pd.DataFrame, contamination="auto", random_state: int = 42) -> pd.DataFrame:
    """Row-level anomaly flags via Isolation Forest, broadcast across numeric columns."""
    # Isolation Forest can't handle NaNs; impute a median warm-start purely
    # for the purpose of scoring anomalies (does not touch the caller's data).
    filled = numeric_df.apply(lambda s: s.fillna(s.median()))
    if filled.shape[0] < 2 or filled.shape[1] == 0:
        return pd.DataFrame(False, index=numeric_df.index, columns=numeric_df.columns)

    model = IsolationForest(n_estimators=200, contamination=contamination, random_state=random_state)
    row_is_outlier = model.fit_predict(filled) == -1  # -1 = anomaly, 1 = normal
    mask = pd.DataFrame(
        np.repeat(row_is_outlier[:, None], filled.shape[1], axis=1),
        index=numeric_df.index,
        columns=numeric_df.columns,
    )
    return mask


def outlier_anomaly_scores(df: pd.DataFrame, random_state: int = 42) -> pd.Series:
    """
    Continuous Isolation Forest anomaly score per row (lower = more anomalous).
    Useful for ranking/inspecting flagged rows rather than a binary mask.
    """
    numeric_df = df.select_dtypes(include=np.number)
    if numeric_df.empty:
        return pd.Series(dtype=float, index=df.index)
    filled = numeric_df.apply(lambda s: s.fillna(s.median()))
    model = IsolationForest(n_estimators=200, contamination="auto", random_state=random_state)
    model.fit(filled)
    return pd.Series(model.score_samples(filled), index=df.index, name="anomaly_score")


# --------------------------------------------------------------------------
# Feature selection  (Pipeline Stage 2 - proposal Section 3.7 / Appendix D b)
# --------------------------------------------------------------------------

def select_relevant_features(
    df: pd.DataFrame,
    target: str,
    candidates: list[str] | None = None,
    threshold: float = FEATURE_RELEVANCE_THRESHOLD,
) -> FeatureSelectionResult:
    """
    Rank candidate predictor columns for `target` using the relevance
    measures named in the proposal (Section 3.7 Stage 2 / Section 3.8):
    - numeric target vs numeric predictor  -> Pearson correlation
    - categorical target/predictor pairs   -> Cramer's V (chi-square based)
    - mixed numeric/categorical pairs      -> normalized mutual information

    Only rows where the target is observed are used to compute relevance
    (Stage 3 partitioning happens downstream in impute_ml_chained, but
    scoring must also avoid leaking missing-target rows).

    Returns a FeatureSelectionResult with predictors clearing `threshold`;
    if none clear it, all candidates are returned so imputation is never
    left without predictors.
    """
    if candidates is None:
        candidates = [c for c in df.columns if c != target]

    observed = df[df[target].notna()]
    target_is_numeric = pd.api.types.is_numeric_dtype(df[target])
    scores: dict[str, float] = {}

    for col in candidates:
        if col == target or observed[col].notna().sum() < 2:
            scores[col] = 0.0
            continue
        try:
            scores[col] = _relevance_score(observed[target], observed[col], target_is_numeric)
        except Exception:
            scores[col] = 0.0

    selected = [c for c, s in scores.items() if abs(s) >= threshold]
    if not selected:
        selected = list(candidates)  # fail-safe: never starve the model of predictors

    return FeatureSelectionResult(target=target, selected_predictors=selected, scores=scores)


def _relevance_score(target: pd.Series, predictor: pd.Series, target_is_numeric: bool) -> float:
    """
    Dispatch to the relevance measures named in proposal Section 3.7 Stage 2 /
    Appendix D(b): "Pearson or Spearman correlation... For categorical
    variables, chi-square tests and mutual information measures."

    - numeric vs numeric   -> max(|Pearson r|, |Spearman rho|)  (linear + monotonic)
    - categorical vs categorical -> max(Cramer's V from chi-square, normalized mutual information)
    - mixed pair           -> mutual information (handles either direction)
    """
    pair = pd.concat([target, predictor], axis=1).dropna()
    if len(pair) < 2:
        return 0.0
    t, p = pair.iloc[:, 0], pair.iloc[:, 1]
    predictor_is_numeric = pd.api.types.is_numeric_dtype(p)

    if target_is_numeric and predictor_is_numeric:
        if t.std() == 0 or p.std() == 0:
            return 0.0
        from scipy.stats import spearmanr

        pearson_r = float(t.corr(p))
        spearman_rho = float(spearmanr(t, p).correlation) if len(t) > 1 else 0.0
        spearman_rho = 0.0 if np.isnan(spearman_rho) else spearman_rho
        return pearson_r if abs(pearson_r) >= abs(spearman_rho) else spearman_rho

    if (not target_is_numeric) and (not predictor_is_numeric):
        chi_sq_score = _cramers_v(t.astype(str), p.astype(str))
        mi_score = _normalized_mutual_info_categorical(t.astype(str), p.astype(str))
        return max(chi_sq_score, mi_score)

    # Mixed numeric/categorical pair -> mutual information
    if target_is_numeric:
        cats = pd.factorize(p.astype(str))[0].reshape(-1, 1)
        mi = mutual_info_regression(cats, t, discrete_features=[True], random_state=0)
    else:
        nums = p.to_numpy().reshape(-1, 1)
        mi = mutual_info_classif(nums, t.astype(str), random_state=0)
    return float(mi[0])


def _normalized_mutual_info_categorical(a: pd.Series, b: pd.Series) -> float:
    """Mutual information between two categorical series, computed via factorized labels."""
    codes = pd.factorize(b)[0].reshape(-1, 1)
    mi = mutual_info_classif(codes, a, discrete_features=[True], random_state=0)
    return float(mi[0])


def _cramers_v(a: pd.Series, b: pd.Series) -> float:
    """Cramer's V effect size derived from a chi-square test of independence."""
    from scipy.stats import chi2_contingency

    table = pd.crosstab(a, b)
    if table.shape[0] < 2 or table.shape[1] < 2:
        return 0.0
    chi2, _, _, _ = chi2_contingency(table)
    n = table.to_numpy().sum()
    phi2 = chi2 / n
    r, k = table.shape
    denom = min(r - 1, k - 1)
    return float(np.sqrt(phi2 / denom)) if denom > 0 else 0.0


# --------------------------------------------------------------------------
# Imputation
# --------------------------------------------------------------------------

def impute_missing(
    df: pd.DataFrame,
    method: ImputationMethod,
    n_neighbors: int = 5,
    rf_estimators: int = 50,
    random_state: int = 42,
    relevance_threshold: float = FEATURE_RELEVANCE_THRESHOLD,
    diagnostics: dict | None = None,
) -> pd.DataFrame:
    """
    Impute missing values using the selected strategy.

    Methods
    -------
    knn : K-Nearest-Neighbors imputation over numeric columns.
    iterative_rf : generic multivariate imputation (numeric columns only) via
        sklearn's IterativeImputer with a RandomForestRegressor.
    ml_chained : the proposal's full ML imputation engine (Section 3.7 Stages
        2-5, Appendix D) — per-column feature selection, encoding/scaling
        fitted only on complete rows, and chained RandomForestRegressor /
        RandomForestClassifier models for numeric and categorical targets
        respectively.
    drop_rows : simply drop any row containing a missing value.
    """
    if method == "drop_rows":
        return df.dropna().reset_index(drop=True)

    if method == "ml_chained":
        return impute_ml_chained(
            df,
            rf_estimators=rf_estimators,
            random_state=random_state,
            relevance_threshold=relevance_threshold,
            diagnostics=diagnostics,
        )

    out = df.copy()
    numeric_cols = out.select_dtypes(include=np.number).columns.tolist()
    categorical_cols = [c for c in out.columns if c not in numeric_cols]

    id_like_cols = [c for c in categorical_cols if is_id_like_column(out, c)]
    regular_cat_cols = [c for c in categorical_cols if c not in id_like_cols]

    if diagnostics is not None:
        diagnostics["id_columns"] = id_like_cols
        diagnostics["id_missing_mask"] = (
            df[id_like_cols].isna().any(axis=1) if id_like_cols else pd.Series(False, index=df.index)
        )

    # ID-like columns should not be imputed via mode (it creates fabricated
    # identities). Instead, use a stable placeholder.
    if id_like_cols:
        for c in id_like_cols:
            out[c] = out[c].where(out[c].notna(), "unknown")

    # Other categorical columns: most-frequent imputation for numeric-only
    # methods, since KNN/Iterative RF only operate on numeric predictors.
    if regular_cat_cols:
        cat_imputer = SimpleImputer(strategy="most_frequent")
        out[regular_cat_cols] = cat_imputer.fit_transform(out[regular_cat_cols])


    if not numeric_cols:
        return out

    elif method == "knn":
        knn_imputer = KNNImputer(n_neighbors=n_neighbors)
        out[numeric_cols] = knn_imputer.fit_transform(out[numeric_cols])

    elif method == "iterative_rf":
        estimator = RandomForestRegressor(
            n_estimators=rf_estimators, random_state=random_state, n_jobs=-1
        )
        iter_imputer = IterativeImputer(
            estimator=estimator, random_state=random_state, max_iter=10
        )
        out[numeric_cols] = iter_imputer.fit_transform(out[numeric_cols])

    else:
        raise ValueError(f"Unknown imputation method: {method}")

    return out


def impute_ml_chained(
    df: pd.DataFrame,
    rf_estimators: int = 50,
    random_state: int = 42,
    relevance_threshold: float = FEATURE_RELEVANCE_THRESHOLD,
    max_predictors: int = 15,
    diagnostics: dict | None = None,
) -> pd.DataFrame:
    """
    ML-based chained imputation engine implementing the proposal's Appendix D
    algorithm (Stages 2-5 of Section 3.7):

        For each target column Y_i with missing values, ordered by ascending
        missingness (easiest/most-informed columns filled first, MICE-style):
          a. Identify Y_i.
          b. Select relevant predictors X_selected via correlation / Cramer's V /
             mutual information (select_relevant_features).
          c. Partition rows into Complete (Y_i observed) and Incomplete (Y_i
             missing) using the *current* working frame, so previously imputed
             columns are available as predictors for later columns (chaining).
          d. Fit OneHot encoding and StandardScaler on Complete rows only, to
             prevent leakage from imputed/incomplete rows into the transform.
          e. Train RandomForestRegressor (numeric Y_i) or RandomForestClassifier
             (categorical Y_i) on Complete rows.
          f. Predict Y_i for Incomplete rows and write back into the working
             frame.

    A simple median/mode warm start is used only to supply provisional values
    to *predictor* columns that are themselves still missing during early
    iterations; the target column's own missing cells are only ever filled by
    the trained model in step (f), never by the warm start.
    """
    work = df.copy()
    numeric_cols = set(work.select_dtypes(include=np.number).columns)

    # --- ID-column exception (proposal's identifier-handling consideration) ---
    # Unique identifier columns (e.g. "customer_id") are never ML-modeled:
    # their values carry no generalizable inter-variable signal, so training
    # a RandomForestClassifier to "predict" a missing ID would fabricate a
    # plausible-looking but meaningless value. They're also excluded as
    # *predictors* for every other column, since a near-unique ID would let a
    # model effectively memorize row identity instead of learning real
    # relationships. Missing IDs are labelled "unknown" instead; row
    # reordering (moving those rows to the bottom) is applied afterwards by
    # move_unmatched_ids_to_bottom(), once the rest of the row has been
    # imputed normally.
    id_like_cols = detect_id_like_columns(work)
    id_missing_row_mask = (
        work[id_like_cols].isna().any(axis=1) if id_like_cols else pd.Series(False, index=work.index)
    )
    for c in id_like_cols:
        work[c] = work[c].where(work[c].notna(), "unknown")

    missing_cols = [c for c in work.columns if c not in id_like_cols and work[c].isna().any()]
    if diagnostics is not None:
        diagnostics["id_columns"] = id_like_cols
        diagnostics["id_missing_mask"] = id_missing_row_mask
    if not missing_cols:
        if diagnostics is not None:
            diagnostics["selection_log"] = {}
            diagnostics["imputation_order"] = []
            diagnostics["trained_models"] = {}
        return work

    # Order columns by ascending missingness so well-populated columns are
    # imputed first and become reliable predictors for sparser columns.
    missing_cols = sorted(missing_cols, key=lambda c: work[c].isna().sum())

    original_missing_mask = work[missing_cols].isna()

    # Warm-start ONLY a scratch copy used to feed predictor values; the
    # target column being modeled in each loop iteration is excluded so its
    # eventual fill always comes from the RF model, not this warm start.
    # ID-like columns are already fully observed ("unknown" placeholder) at
    # this point, so they pass through untouched here.
    warm = work.copy()
    for col in warm.columns:
        if warm[col].isna().any():
            if col in numeric_cols:
                warm[col] = warm[col].fillna(warm[col].median())
            else:
                mode = warm[col].mode(dropna=True)
                warm[col] = warm[col].fillna(mode.iloc[0] if not mode.empty else "missing")

    selection_log: dict[str, FeatureSelectionResult] = {}
    trained_models: dict[str, dict] = {}

    for target in missing_cols:
        target_is_numeric = target in numeric_cols
        candidates = [c for c in work.columns if c != target and c not in id_like_cols]

        fs_result = select_relevant_features(work, target, candidates, threshold=relevance_threshold)
        predictors = fs_result.selected_predictors
        # Cap predictor count for tractability on wide datasets; keep the
        # strongest-scoring ones.
        if len(predictors) > max_predictors:
            predictors = sorted(predictors, key=lambda c: abs(fs_result.scores.get(c, 0.0)), reverse=True)[:max_predictors]
        selection_log[target] = fs_result

        target_missing_mask = original_missing_mask[target]
        if not target_missing_mask.any():
            continue

        # Stage 3: partition using the current (chained) working frame.
        complete_rows = work.loc[~target_missing_mask]
        incomplete_rows = warm.loc[target_missing_mask, predictors]
        if complete_rows.empty or not predictors:
            continue

        X_train_raw = complete_rows[predictors]
        y_train = complete_rows[target]

        # Stage 4: encode categoricals (OneHot or Ordinal by cardinality), scale numerics — fit on complete rows only.
        X_train, X_predict, feature_names, transformers = _encode_and_scale(X_train_raw, incomplete_rows, numeric_cols)
        if X_train.shape[1] == 0:
            continue

        # Stage 5: chained ML imputation.
        if target_is_numeric:
            model = RandomForestRegressor(n_estimators=rf_estimators, random_state=random_state, n_jobs=-1)
        else:
            model = RandomForestClassifier(n_estimators=rf_estimators, random_state=random_state, n_jobs=-1)

        model.fit(X_train, y_train)
        predictions = model.predict(X_predict)

        work.loc[target_missing_mask, target] = predictions
        warm.loc[target_missing_mask, target] = predictions  # available for later columns

        # Persist the fitted model + transformers so the pipeline can be
        # exported for reuse/technical evaluation (proposal Deliverables).
        trained_models[target] = {
            "model": model,
            "target_is_numeric": target_is_numeric,
            "predictors": predictors,
            "feature_names": feature_names,
            "transformers": transformers,
        }

    if diagnostics is not None:
        diagnostics["selection_log"] = selection_log
        diagnostics["imputation_order"] = missing_cols
        diagnostics["trained_models"] = trained_models

    return work


def move_unmatched_ids_to_bottom(imputed_df: pd.DataFrame, diagnostics: dict | None) -> pd.DataFrame:
    """
    Second half of the ID-column exception: rows whose identifier was
    originally missing (now labelled "unknown") are moved to the bottom of
    the dataset, after every row with a genuine identifier. Relative order
    is preserved within both groups. The dataframe is returned unchanged if
    no identifier column was detected, or none was missing.

    `diagnostics` should be the dict passed to impute_missing()/
    impute_ml_chained(), which records "id_missing_mask" (a boolean Series,
    aligned to the pre-imputation row index, marking rows with a missing ID).
    """
    if not diagnostics:
        return imputed_df
    mask = diagnostics.get("id_missing_mask")
    if mask is None or not mask.any():
        return imputed_df

    mask = mask.reindex(imputed_df.index, fill_value=False)
    ordered = pd.concat([imputed_df.loc[~mask], imputed_df.loc[mask]], axis=0)
    return ordered.reset_index(drop=True)


def export_models_bytes(diagnostics: dict) -> bytes:
    """
    Serialize the per-column trained models + fitted transformers captured
    during impute_ml_chained() into a single joblib-compatible byte blob,
    suitable for a Streamlit download button (proposal Deliverables:
    "Trained machine learning models exported for reuse and technical
    evaluation").
    """
    trained_models = diagnostics.get("trained_models") if diagnostics else None
    if not trained_models:
        raise DataValidationError("No trained models available to export. Run ML Chained imputation first.")
    buffer = io.BytesIO()
    joblib.dump(trained_models, buffer)
    return buffer.getvalue()


def _encode_and_scale(train_df: pd.DataFrame, predict_df: pd.DataFrame, numeric_cols: set, onehot_limit: int = ONEHOT_CARDINALITY_LIMIT):
    """
    Fit numeric scaling and categorical encoding on `train_df` only, then
    transform both `train_df` and `predict_df`. Per proposal Stage 4:
    "Categorical variables are encoded using One-Hot Encoding or Ordinal
    Encoding depending on their nature" — low-cardinality categoricals
    (<= onehot_limit unique values) get OneHot; higher-cardinality ones get
    Ordinal, to avoid a dimensionality explosion.

    Returns dense numpy arrays, the combined feature name list, and a
    transformers dict ({"scaler":..., "onehot":..., "ordinal":..., predictor
    lists}) so the fitted pipeline can be persisted for model export.
    """
    predictor_numeric = [c for c in train_df.columns if c in numeric_cols]
    predictor_categorical = [c for c in train_df.columns if c not in numeric_cols]

    onehot_cols = [c for c in predictor_categorical if train_df[c].astype(str).nunique() <= onehot_limit]
    ordinal_cols = [c for c in predictor_categorical if c not in onehot_cols]

    blocks_train, blocks_predict, feature_names = [], [], []
    transformers = {
        "numeric_cols": predictor_numeric,
        "onehot_cols": onehot_cols,
        "ordinal_cols": ordinal_cols,
        "scaler": None,
        "onehot": None,
        "ordinal": None,
    }

    if predictor_numeric:
        scaler = StandardScaler()
        blocks_train.append(scaler.fit_transform(train_df[predictor_numeric]))
        blocks_predict.append(scaler.transform(predict_df[predictor_numeric]))
        feature_names.extend(predictor_numeric)
        transformers["scaler"] = scaler

    if onehot_cols:
        encoder = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
        blocks_train.append(encoder.fit_transform(train_df[onehot_cols].astype(str)))
        blocks_predict.append(encoder.transform(predict_df[onehot_cols].astype(str)))
        feature_names.extend(encoder.get_feature_names_out(onehot_cols).tolist())
        transformers["onehot"] = encoder

    if ordinal_cols:
        ordinal_encoder = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)
        blocks_train.append(ordinal_encoder.fit_transform(train_df[ordinal_cols].astype(str)))
        blocks_predict.append(ordinal_encoder.transform(predict_df[ordinal_cols].astype(str)))
        feature_names.extend(ordinal_cols)
        transformers["ordinal"] = ordinal_encoder

    if not blocks_train:
        return np.empty((len(train_df), 0)), np.empty((len(predict_df), 0)), [], transformers

    X_train = np.hstack(blocks_train)
    X_predict = np.hstack(blocks_predict)
    return X_train, X_predict, feature_names, transformers


# --------------------------------------------------------------------------
# Data quality metrics & before/after comparison (Deliverables, Appendix C)
# --------------------------------------------------------------------------

def data_quality_metrics(df: pd.DataFrame) -> dict:
    """
    Completeness, uniqueness, and consistency rates for a dataset, used to
    build the before/after comparison dashboard described in the proposal.
    """
    if df is None or df.empty:
        return {"completeness": 0.0, "uniqueness": 0.0, "consistency": 0.0, "n_rows": 0, "n_cols": 0}

    n_rows, n_cols = df.shape
    total_cells = n_rows * n_cols
    completeness = 1 - (df.isna().sum().sum() / total_cells) if total_cells else 0.0

    n_dupes = int(df.duplicated().sum())
    uniqueness = 1 - (n_dupes / n_rows) if n_rows else 0.0

    # Consistency: proportion of columns free of mixed Python types among
    # non-null values (a proxy for formatting/type consistency).
    inconsistent_cols = sum(1 for c in df.columns if _has_mixed_types(df[c]))
    consistency = 1 - (inconsistent_cols / n_cols) if n_cols else 0.0

    return {
        "completeness": round(float(completeness), 4),
        "uniqueness": round(float(uniqueness), 4),
        "consistency": round(float(consistency), 4),
        "n_rows": n_rows,
        "n_cols": n_cols,
    }


def compare_data_quality(before_df: pd.DataFrame, after_df: pd.DataFrame) -> pd.DataFrame:
    """Return a tidy before/after/improvement table for the three quality metrics."""
    before = data_quality_metrics(before_df)
    after = data_quality_metrics(after_df)
    rows = []
    for metric in ("completeness", "uniqueness", "consistency"):
        rows.append(
            {
                "metric": metric,
                "before": before[metric],
                "after": after[metric],
                "improvement": round(after[metric] - before[metric], 4),
            }
        )
    return pd.DataFrame(rows)


def cleaning_impact_summary(
    raw_df: pd.DataFrame,
    cleaned_df: pd.DataFrame | None = None,
    imputed_df: pd.DataFrame | None = None,
    outlier_mask: pd.DataFrame | None = None,
) -> dict:
    """
    Explicit before/after rates named in proposal Section 3.9 ("missing value
    reduction rate, duplicate removal, outlier detection rate and overall
    completeness improvement"):

    - missing_value_reduction_rate: fraction of originally-missing cells that
      are filled by the final (imputed, or else cleaned) dataset.
    - duplicate_removal_rate: fraction of duplicate rows in the raw data that
      were removed by cleaning.
    - outlier_detection_rate: fraction of rows in the cleaned dataset flagged
      as outliers by the current outlier mask (share of data needing review).
    """
    raw_missing = int(raw_df.isna().sum().sum())
    final_df = imputed_df if imputed_df is not None else cleaned_df
    final_missing = int(final_df.isna().sum().sum()) if final_df is not None else raw_missing
    missing_value_reduction_rate = (
        round((raw_missing - final_missing) / raw_missing, 4) if raw_missing else 0.0
    )

    raw_dupes = int(raw_df.duplicated().sum())
    cleaned_dupes = int(cleaned_df.duplicated().sum()) if cleaned_df is not None else raw_dupes
    duplicate_removal_rate = round((raw_dupes - cleaned_dupes) / raw_dupes, 4) if raw_dupes else 0.0

    outlier_detection_rate = 0.0
    if outlier_mask is not None and not outlier_mask.empty:
        n_rows = len(outlier_mask)
        flagged = int(outlier_mask.any(axis=1).sum())
        outlier_detection_rate = round(flagged / n_rows, 4) if n_rows else 0.0

    return {
        "missing_value_reduction_rate": missing_value_reduction_rate,
        "duplicate_removal_rate": duplicate_removal_rate,
        "outlier_detection_rate": outlier_detection_rate,
        "raw_missing_cells": raw_missing,
        "final_missing_cells": final_missing,
        "raw_duplicate_rows": raw_dupes,
        "cleaned_duplicate_rows": cleaned_dupes,
    }


class StageTimer:
    """
    Lightweight instrumentation for the "Processing Time Efficiency"
    evaluation criterion (proposal Section 3.14): measures wall-clock time
    for each pipeline stage from upload to output.

    Usage:
        timer = StageTimer()
        with timer.stage("cleaning"):
            cleaned = clean_data(raw)
        with timer.stage("imputation"):
            imputed = impute_missing(cleaned, method="ml_chained")
        timer.as_dataframe()  # -> tidy stage/seconds table
    """

    def __init__(self):
        self.durations: dict[str, float] = {}

    class _StageContext:
        def __init__(self, timer: "StageTimer", name: str):
            self._timer = timer
            self._name = name
            self._start = None

        def __enter__(self):
            self._start = time.perf_counter()
            return self

        def __exit__(self, exc_type, exc, tb):
            self._timer.durations[self._name] = round(time.perf_counter() - self._start, 4)
            return False

    def stage(self, name: str) -> "StageTimer._StageContext":
        return StageTimer._StageContext(self, name)

    def as_dataframe(self) -> pd.DataFrame:
        if not self.durations:
            return pd.DataFrame(columns=["stage", "seconds"])
        return pd.DataFrame(
            [{"stage": k, "seconds": v} for k, v in self.durations.items()]
        ).sort_values("seconds", ascending=False).reset_index(drop=True)


# --------------------------------------------------------------------------
# Benchmarking / evaluation (Section 3.9 System Validation, Section 3.14)
# --------------------------------------------------------------------------

def evaluate_imputation(
    df: pd.DataFrame,
    method: ImputationMethod = "ml_chained",
    baseline: ImputationMethod = "knn",
    missing_rate: float = 0.15,
    random_state: int = 42,
    **method_kwargs,
) -> dict:
    """
    Simulated ground-truth evaluation (proposal Section 3.9, Track 1):
    randomly mask `missing_rate` of the currently-observed cells in a
    complete-enough copy of `df`, run both `method` and `baseline`, then
    score against the true values:
    - RMSE for numeric columns
    - classification accuracy for categorical columns

    Only columns with no pre-existing missing values are eligible for
    masking, so the injected ground truth is unambiguous.
    """
    rng = np.random.default_rng(random_state)
    eligible_cols = [c for c in df.columns if df[c].notna().all()]
    if not eligible_cols:
        raise DataValidationError(
            "No fully-observed columns available to build a ground-truth evaluation set. "
            "Try this on a cleaned dataset with at least one complete column."
        )

    base_df = df.copy()
    ground_truth = base_df[eligible_cols].copy()
    masked_df = base_df.copy()
    mask_positions: dict[str, np.ndarray] = {}

    for col in eligible_cols:
        n = len(masked_df)
        n_mask = max(1, int(n * missing_rate))
        idx = rng.choice(n, size=n_mask, replace=False)
        mask_positions[col] = idx
        masked_df.loc[masked_df.index[idx], col] = np.nan

    def _run(m: str) -> pd.DataFrame:
        if m == "ml_chained":
            return impute_ml_chained(masked_df, **{k: v for k, v in method_kwargs.items() if k in ("rf_estimators", "random_state", "relevance_threshold")})
        return impute_missing(masked_df, method=m, **{k: v for k, v in method_kwargs.items() if k in ("n_neighbors", "rf_estimators", "random_state")})

    proposed_result = _run(method)
    baseline_result = _run(baseline)

    numeric_cols = [c for c in eligible_cols if pd.api.types.is_numeric_dtype(base_df[c])]
    categorical_cols = [c for c in eligible_cols if c not in numeric_cols]

    def _score(result_df: pd.DataFrame) -> dict:
        rmses, accs = [], []
        for col in numeric_cols:
            idx = mask_positions[col]
            true_vals = ground_truth[col].iloc[idx]
            pred_vals = result_df[col].iloc[idx]
            if pred_vals.isna().any():
                continue
            rmses.append(float(np.sqrt(mean_squared_error(true_vals, pred_vals))))
        for col in categorical_cols:
            idx = mask_positions[col]
            true_vals = ground_truth[col].iloc[idx].astype(str)
            pred_vals = result_df[col].iloc[idx].astype(str)
            accs.append(float(accuracy_score(true_vals, pred_vals)))
        return {
            "rmse_mean": float(np.mean(rmses)) if rmses else None,
            "rmse_by_column": dict(zip(numeric_cols, rmses)) if rmses else {},
            "accuracy_mean": float(np.mean(accs)) if accs else None,
            "accuracy_by_column": dict(zip(categorical_cols, accs)) if accs else {},
        }

    return {
        "method": method,
        "baseline": baseline,
        "missing_rate": missing_rate,
        "proposed": _score(proposed_result),
        "baseline_scores": _score(baseline_result),
    }


def evaluate_outlier_detection(
    df: pd.DataFrame,
    method: OutlierMethod = "isolation_forest",
    baseline: OutlierMethod = "iqr",
    contamination_rate: float = 0.05,
    outlier_scale: float = 6.0,
    random_state: int = 42,
) -> dict:
    """
    Synthetic ground-truth evaluation (proposal Section 3.9, Track 1):
    inject synthetic outliers at known positions by perturbing randomly
    chosen numeric cells by `outlier_scale` standard deviations, then compare
    `method` against `baseline` using precision, recall, and F1-score against
    the known injection positions.
    """
    rng = np.random.default_rng(random_state)
    numeric_df = df.select_dtypes(include=np.number)
    if numeric_df.shape[1] == 0:
        raise DataValidationError("No numeric columns available for outlier-detection evaluation.")

    contaminated = numeric_df.copy()
    n_rows = len(contaminated)
    n_outliers = max(1, int(n_rows * contamination_rate))
    outlier_rows = rng.choice(n_rows, size=n_outliers, replace=False)
    true_mask = pd.Series(False, index=contaminated.index)
    true_mask.iloc[outlier_rows] = True

    col_list = list(contaminated.columns)
    for row in outlier_rows:
        col = col_list[rng.integers(0, len(col_list))]
        std = contaminated[col].std() or 1.0
        direction = 1 if rng.integers(0, 2) == 1 else -1
        contaminated.iloc[row, contaminated.columns.get_loc(col)] += direction * outlier_scale * std

    full_df = df.copy()
    full_df[numeric_df.columns] = contaminated

    def _row_flags(m: str) -> pd.Series:
        mask_df = detect_outliers(full_df, method=m, random_state=random_state)
        if mask_df.empty:
            return pd.Series(False, index=full_df.index)
        return mask_df.any(axis=1)

    def _prf(pred: pd.Series) -> dict:
        return {
            "precision": float(precision_score(true_mask, pred, zero_division=0)),
            "recall": float(recall_score(true_mask, pred, zero_division=0)),
            "f1": float(f1_score(true_mask, pred, zero_division=0)),
        }

    proposed_pred = _row_flags(method)
    baseline_pred = _row_flags(baseline)

    return {
        "method": method,
        "baseline": baseline,
        "n_injected_outliers": n_outliers,
        "proposed": _prf(proposed_pred),
        "baseline_scores": _prf(baseline_pred),
    }


# --------------------------------------------------------------------------
# Usability evaluation (Section 3.9 / 3.14 - Likert-scale user satisfaction)
# --------------------------------------------------------------------------

USABILITY_QUESTIONS = [
    "ease_of_use",
    "interface_clarity",
    "confidence_in_results",
    "overall_satisfaction",
]
USABILITY_ACCEPTANCE_THRESHOLD = 4.0
USABILITY_MIN_RESPONDENTS = 15


def usability_summary(responses: list[dict]) -> dict:
    """
    Aggregate Likert-scale (1-5) usability responses per proposal Section 3.9
    ("Likert scale (1-5) questionnaire administered to at least 15 users...
    ease of use, interface clarity, confidence in results, and overall
    satisfaction. A mean score of 4.0 or higher is considered acceptable").

    Parameters
    ----------
    responses : list of dicts, each with keys in USABILITY_QUESTIONS mapping
        to an integer 1-5.
    """
    n = len(responses)
    if n == 0:
        return {
            "n_respondents": 0,
            "per_question_mean": {q: None for q in USABILITY_QUESTIONS},
            "overall_mean": None,
            "meets_threshold": False,
            "meets_sample_size": False,
        }

    per_question_mean = {
        q: round(float(np.mean([r[q] for r in responses if q in r])), 2) for q in USABILITY_QUESTIONS
    }
    overall_mean = round(float(np.mean(list(per_question_mean.values()))), 2)

    return {
        "n_respondents": n,
        "per_question_mean": per_question_mean,
        "overall_mean": overall_mean,
        "meets_threshold": overall_mean >= USABILITY_ACCEPTANCE_THRESHOLD,
        "meets_sample_size": n >= USABILITY_MIN_RESPONDENTS,
    }


# --------------------------------------------------------------------------
# Convenience summary
# --------------------------------------------------------------------------

def missingness_summary(df: pd.DataFrame) -> pd.DataFrame:
    """Return a per-column table of missing counts and percentages, sorted descending."""
    n = len(df)
    missing = df.isna().sum()
    pct = (missing / n * 100).round(2) if n else missing * 0
    summary = pd.DataFrame({"missing_count": missing, "missing_pct": pct})
    return summary.sort_values("missing_count", ascending=False)
