from __future__ import annotations
import numpy as np

def make_windows(features, labels, sequence_length=10, stride=1):
    """Create windows from one already sorted sequence; caller must split by sequence first."""
    X = np.asarray(features, dtype=np.float32)
    y = np.asarray(labels)
    if X.ndim != 2 or len(X) != len(y):
        raise ValueError("features must be NxF and labels length must equal N")
    if sequence_length < 1 or stride < 1:
        raise ValueError("sequence_length and stride must be positive")
    xs, ys, ends = [], [], []
    for end in range(sequence_length - 1, len(X), stride):
        window = X[end-sequence_length+1:end+1]
        target = y[end]
        if np.isnan(target):
            continue
        xs.append(window)
        ys.append(target)
        ends.append(end)
    if not xs:
        return np.empty((0, sequence_length, X.shape[1]), dtype=np.float32), np.empty((0,)), np.empty((0,), dtype=int)
    return np.stack(xs), np.asarray(ys), np.asarray(ends)
