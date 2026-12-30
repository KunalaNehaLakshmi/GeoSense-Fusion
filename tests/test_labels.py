import pandas as pd
from geosense.data.labels import future_event_labels

def test_future_label_excludes_current_row():
    ts = pd.to_datetime(["2025-01-01T00:00:00Z", "2025-01-01T00:00:01Z", "2025-01-01T00:00:02Z"])
    out = future_event_labels(ts, [1, 0, 0], 1.1)
    assert out.iloc[0] == 0
