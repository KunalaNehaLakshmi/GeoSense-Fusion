from __future__ import annotations
import numpy as np
import pandas as pd

def chronological_split(df, timestamp_col, test_fraction=0.2, validation_fraction=0.15):
    if not 0 < test_fraction < 1 or not 0 <= validation_fraction < 1:
        raise ValueError("Fractions must be in [0,1), with test_fraction > 0")
    ordered = df.sort_values(timestamp_col, kind="stable").reset_index(drop=True)
    n = len(ordered)
    n_test = max(1, int(round(n * test_fraction)))
    n_val = max(1, int(round((n - n_test) * validation_fraction))) if validation_fraction else 0
    train_end = n - n_test - n_val
    if train_end < 1:
        raise ValueError("Not enough rows for requested split fractions")
    return ordered.iloc[:train_end].copy(), ordered.iloc[train_end:n-n_test].copy(), ordered.iloc[n-n_test:].copy()

def group_split(df, group_col, test_fraction=0.2, seed=42):
    groups = np.array(pd.Series(df[group_col].dropna().unique()))
    if len(groups) < 2:
        raise ValueError("Need at least two groups for a group split")
    rng = np.random.default_rng(seed)
    rng.shuffle(groups)
    n_test = max(1, min(len(groups)-1, int(round(len(groups)*test_fraction))))
    test_groups = set(groups[:n_test])
    mask = df[group_col].isin(test_groups)
    return df.loc[~mask].copy(), df.loc[mask].copy()
