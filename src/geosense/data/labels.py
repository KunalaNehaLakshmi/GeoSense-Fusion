"""Timestamp-aware future-event labels.

Rule for row i and horizon H (seconds): look only at samples strictly after t_i and up to t_i + H.
  * any positive event observed in that window            -> 1  (certain, even if the window is truncated)
  * no positive event AND the window is fully observed     -> 0
  * no positive event AND the window runs past the data    -> NaN (unknown; never fabricated as 0)
"""
from __future__ import annotations
import numpy as np
import pandas as pd


def future_event_labels(timestamps, labels, horizon_seconds: float, positive_label=1, negative_label=0):
    if horizon_seconds <= 0:
        raise ValueError("horizon_seconds must be positive")
    ts = pd.to_datetime(pd.Series(timestamps), errors="coerce", utc=True)
    y = pd.to_numeric(pd.Series(labels), errors="coerce")
    if len(ts) != len(y):
        raise ValueError("timestamps and labels must have equal length")
    if ts.isna().any():
        raise ValueError("Invalid timestamps exist; resolve them before label construction")
    if not ts.is_monotonic_increasing:
        raise ValueError("Sequence must be sorted chronologically")
    n = len(y)
    out = np.full(n, np.nan, dtype=float)
    if n == 0:
        return pd.Series(out, name=f"future_blockage_{horizon_seconds:g}s")
    times = (ts - ts.iloc[0]).dt.total_seconds().to_numpy()      # unit-agnostic (pandas 3 uses us, pandas 2 ns)
    values = y.to_numpy(dtype=float)
    pos = (values == positive_label).astype(float)
    unknown = np.isnan(values).astype(float)
    cp = np.concatenate([[0.0], np.cumsum(pos)])
    cu = np.concatenate([[0.0], np.cumsum(unknown)])
    last_time = times[-1]
    for i in range(n):
        j = int(np.searchsorted(times, times[i] + horizon_seconds, side="right"))
        if j <= i + 1:                       # no future samples inside the window
            future_pos, future_unk = 0.0, 0.0
        else:
            future_pos, future_unk = cp[j] - cp[i + 1], cu[j] - cu[i + 1]
        fully_observed = times[i] + horizon_seconds <= last_time + 1e-9
        if future_pos > 0:
            out[i] = 1.0
        elif future_unk > 0 or not fully_observed:
            continue                          # NaN
        else:
            out[i] = 0.0
    return pd.Series(out, index=pd.RangeIndex(n), name=f"future_blockage_{horizon_seconds:g}s")


def validate_binary_labels(labels, allowed=(0, 1)):
    s = pd.Series(labels).dropna()
    observed = set(pd.to_numeric(s, errors="coerce").dropna().unique().tolist())
    if not observed.issubset(set(allowed)):
        raise ValueError(f"Expected labels in {allowed}; found {sorted(observed)}")
    return s.value_counts(dropna=False).sort_index()


def grouped_future_event_labels(frame, *, group_col, timestamp_col, label_col, horizon_seconds, positive_label=1):
    """Build future labels independently per sequence/group to prevent cross-sequence leakage."""
    if group_col not in frame:
        raise KeyError(group_col)
    out = pd.Series(index=frame.index, dtype=float, name=f"future_blockage_{horizon_seconds:g}s")
    for _, group in frame.groupby(group_col, sort=False):
        ordered = group.sort_values(timestamp_col)
        values = future_event_labels(ordered[timestamp_col], ordered[label_col], horizon_seconds,
                                     positive_label=positive_label)
        out.loc[ordered.index] = values.to_numpy()
    return out
