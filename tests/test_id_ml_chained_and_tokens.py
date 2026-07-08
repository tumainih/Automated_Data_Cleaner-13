import pandas as pd

from processing import (
    clean_data,
    impute_ml_chained,
    move_unmatched_ids_to_bottom,
    validate_dataframe,
)


def test_ml_chained_never_predicts_id_and_fills_unknown():
    df = pd.DataFrame(
        {
            "customer_id": ["CUST-01", "CUST-02", None, "CUST-04", None, "CUST-06"],
            "age": [25, None, 40, 35, 22, 60],
            "category": ["Sports", "Books", "Sports", "Books", "Sports", "Books"],
        }
    )

    diagnostics = {}
    imputed = impute_ml_chained(df, diagnostics=diagnostics)

    # ID column: missing values labelled "unknown", never touched by the RF model.
    assert imputed.loc[2, "customer_id"] == "unknown"
    assert imputed.loc[4, "customer_id"] == "unknown"
    assert imputed.loc[0, "customer_id"] == "CUST-01"

    # Every other predictable column is still fully imputed.
    assert imputed["age"].isna().sum() == 0

    # The ID column is never used as a predictor for other targets.
    for fs_result in diagnostics["selection_log"].values():
        assert "customer_id" not in fs_result.selected_predictors


def test_rows_with_missing_id_are_moved_to_bottom_preserving_order():
    df = pd.DataFrame(
        {
            "customer_id": ["CUST-01", "CUST-02", None, "CUST-04", None, "CUST-06"],
            "age": [25, 30, 40, 35, 22, 60],
        }
    )
    diagnostics = {}
    imputed = impute_ml_chained(df, diagnostics=diagnostics)
    final = move_unmatched_ids_to_bottom(imputed, diagnostics)

    assert list(final["customer_id"]) == ["CUST-01", "CUST-02", "CUST-04", "CUST-06", "unknown", "unknown"]
    # Relative order preserved within the "unknown" group (index 2 before index 4).
    assert list(final["age"].tail(2)) == [40, 22]


def test_missing_value_placeholder_tokens_become_nan():
    df = pd.DataFrame(
        {
            "age": ["25", "?", "40"],
            "revenue": ["100.5", "--", "200.0"],
            "rating": ["3", "N/R", "5"],
        }
    )
    cleaned = clean_data(df)
    assert cleaned["age"].isna().sum() == 1
    assert cleaned["revenue"].isna().sum() == 1
    assert cleaned["rating"].isna().sum() == 1


def test_duplicate_id_values_are_flagged_in_validation():
    df = pd.DataFrame(
        {
            "customer_id": ["CUST-01", "CUST-01", "CUST-02"],
            "name": ["Alice", "Bob", "Carol"],
        }
    )
    report = validate_dataframe(df)
    assert report.duplicate_id_columns.get("customer_id") == 1
