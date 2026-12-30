"""Markov-random-field tools.

* mean_field_binary_mrf  : Ising-style mean-field smoothing over an arbitrary graph (offline / spatial).
* causal_mean_field      : ONE-SIDED temporal smoothing of the newest node using only past nodes - safe
                           for online prediction (acausal smoothing would leak future frames).
* chain_potts_map        : exact MAP labelling on a chain (Viterbi) - offline analysis.
* gaussian_chain_smooth  : Gaussian MRF (smoothness prior) fusion of several noisy measurement streams;
                           missing measurements (NaN) are handled by zero weight.  Offline smoother
                           (equivalent to an RTS smoother); the Kalman filter is its causal counterpart.
"""
from __future__ import annotations
import numpy as np
from scipy.linalg import solve_banded


def mean_field_binary_mrf(unary_prob, edges, *, strength=0.8, iterations=10):
    p = np.clip(np.asarray(unary_prob, float), 1e-6, 1 - 1e-6).copy(); n = len(p)
    adj = [[] for _ in range(n)]
    for i, j, w in edges:
        if not (0 <= i < n and 0 <= j < n):
            raise ValueError("edge index out of range")
        adj[i].append((j, float(w))); adj[j].append((i, float(w)))
    logits = np.log(p / (1 - p))
    for _ in range(iterations):
        q = p.copy()
        for i, neigh in enumerate(adj):
            z = logits[i] + strength * sum(w * (2 * p[j] - 1) for j, w in neigh)
            q[i] = 1 / (1 + np.exp(-np.clip(z, -30, 30)))
        p = q
    return p


def causal_mean_field(history, *, strength=0.6, window=4, decay=0.6):
    """history: past (already smoothed) probabilities followed by the newest raw probability.
    Returns the smoothed newest probability using only the last `window` past nodes."""
    h = np.clip(np.asarray(history, float), 1e-6, 1 - 1e-6)
    if len(h) == 1:
        return float(h[0])
    z = np.log(h[-1] / (1 - h[-1]))
    past = h[-1 - window:-1][::-1]
    w = decay ** np.arange(len(past))
    z += strength * float(np.sum(w * (2 * past - 1)))
    return float(1 / (1 + np.exp(-np.clip(z, -30, 30))))


def chain_potts_map(unary_prob, switch_cost=1.0):
    """Exact MAP of a binary chain: minimise sum(-log p(label)) + switch_cost*[label_t != label_{t+1}]."""
    p = np.clip(np.asarray(unary_prob, float), 1e-6, 1 - 1e-6); n = len(p)
    cost = np.stack([-np.log(1 - p), -np.log(p)], axis=1)
    dp = np.zeros((n, 2)); bp = np.zeros((n, 2), int); dp[0] = cost[0]
    for t in range(1, n):
        for s in (0, 1):
            stay, move = dp[t - 1, s], dp[t - 1, 1 - s] + switch_cost
            bp[t, s] = s if stay <= move else 1 - s
            dp[t, s] = min(stay, move) + cost[t, s]
    lab = np.zeros(n, int); lab[-1] = int(np.argmin(dp[-1]))
    for t in range(n - 1, 0, -1):
        lab[t - 1] = bp[t, lab[t]]
    return lab


def gaussian_chain_smooth(measurements, variances, smoothness=10.0):
    """measurements/variances: arrays (S sources, N frames) (NaN = missing). Minimises
    sum_s sum_t (x_t - z_st)^2 / var_st + smoothness * sum_t (x_{t+1} - 2 x_t + x_{t-1})^2.
    Returns the fused, smoothed 1-D series of length N."""
    z = np.atleast_2d(np.asarray(measurements, float)); v = np.atleast_2d(np.asarray(variances, float))
    S, N = z.shape
    w = np.where(np.isfinite(z) & np.isfinite(v) & (v > 0), 1.0 / np.where(v > 0, v, 1), 0.0)
    b = (w * np.nan_to_num(z)).sum(axis=0); d = w.sum(axis=0)
    if N < 3:
        return b / np.maximum(d, 1e-12)
    D = np.zeros((N - 2, N))
    for i in range(N - 2):
        D[i, i:i + 3] = [1, -2, 1]
    A = np.diag(d + 1e-9) + smoothness * D.T @ D
    ab = np.zeros((5, N))
    for k in range(-2, 3):
        diag = np.diag(A, k)
        if k >= 0: ab[2 - k, k:] = diag
        else: ab[2 - k, :N + k] = diag
    return solve_banded((2, 2), ab, b)
