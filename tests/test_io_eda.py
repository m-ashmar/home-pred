import pandas as pd
from home_pred.io import save_dataframe_csv, load_csv_data
from home_pred.eda import explore_dataframe
from pathlib import Path


def test_save_and_load_csv(tmp_path: Path):
    df = pd.DataFrame({"A": [1, 2], "B": [3, 4]})
    out = tmp_path / "test.csv"
    save_dataframe_csv(df, out)
    loaded = load_csv_data(out)
    assert loaded.equals(df)


def test_explore_dataframe_prints(capsys):
    df = pd.DataFrame({"A": [1, 2], "B": [3, 4]})
    explore_dataframe(df, name="Test Data")
    captured = capsys.readouterr()
    assert "Test Data" in captured.out
    assert "A" in captured.out and "B" in captured.out


