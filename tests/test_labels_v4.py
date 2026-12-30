import numpy as np, pandas as pd, pytest
from geosense.data.labels import future_event_labels, grouped_future_event_labels


def _ts(n): return pd.date_range("2025-01-01", periods=n, freq="1s", tz="UTC")


def test_truncated_horizon_is_nan_not_negative():
    # data ends at t=5; a 5 s horizon is fully observed only for row 0 -> rows 1..4 must be NaN (v3 returned 0.0)
    out = future_event_labels(_ts(6), [0] * 6, 5.0)
    assert out.iloc[0] == 0.0 and out.iloc[1:].isna().all()


def test_positive_inside_truncated_window_is_certain():
    out = future_event_labels(_ts(6), [0, 0, 0, 0, 1, 0], 5.0)
    assert out.iloc[1] == 1.0 and out.iloc[3] == 1.0       # event at t=4 seen -> certain positive even though window is cut


def test_current_row_is_excluded():
    out = future_event_labels(_ts(4), [1, 0, 0, 0], 1.0)
    assert out.iloc[0] == 0.0                              # own label does not count as 'future'


def test_group_isolation():
    f = pd.DataFrame({"g": ["a"] * 3 + ["b"] * 3, "t": list(_ts(3)) * 2, "y": [0, 0, 0, 1, 0, 0]})
    out = grouped_future_event_labels(f, group_col="g", timestamp_col="t", label_col="y", horizon_seconds=2.0)
    assert out.loc[0] == 0.0           # group a never sees group b's positive


def test_unsorted_rejected():
    with pytest.raises(ValueError): future_event_labels(_ts(3)[::-1], [0, 0, 0], 1.0)
