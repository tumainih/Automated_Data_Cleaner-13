import pandas as pd

from processing import impute_missing


def test_id_like_columns_are_filled_with_unknown():
    df = pd.DataFrame(
        {
            "id": ["A1", "A2", None, "A4"],
            "value": [1.0, 2.0, 3.0, None],
        }
    )

    result = impute_missing(df, method="knn")

    assert result.loc[2, "id"] == "unknown"
    assert result.loc[3, "value"] is not None
