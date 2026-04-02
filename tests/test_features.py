import pandas as pd
import pytest
from diagnosis_prediction.features import validate_columns

def test_validate_columns_passes_when_columns_present():
    df = pd.DataFrame({"a": [1], "b": [2]})
    validate_columns(df, ["a", "b"])

def test_validate_columns_raises_when_missing():
    df = pd.DataFrame({"a": [1]})
    with pytest.raises(ValueError):
        validate_columns(df, ["a", "b"])
