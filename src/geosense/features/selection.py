"""Phase 9: Supervised feature importance, mutual information, permutation importance, RFE & scenario stability."""
from __future__ import annotations
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.feature_selection import mutual_info_classif
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler


def rank_features(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    feature_names: list[str],
    seed: int = 42,
) -> pd.DataFrame:
    """Compute training Mutual Information, standardized Logistic coefs, and validation Permutation Importance."""
    # Subsample deterministically if huge for fast, reproducible MI + permutation importance
    rng = np.random.default_rng(seed)
    if len(X_train) > 40000:
        idx_tr = rng.choice(len(X_train), size=40000, replace=False)
        Xtr_s, ytr_s = X_train[idx_tr], y_train[idx_tr]
    else:
        Xtr_s, ytr_s = X_train, y_train
    if len(X_val) > 25000:
        idx_va = rng.choice(len(X_val), size=25000, replace=False)
        Xva_s, yva_s = X_val[idx_va], y_val[idx_va]
    else:
        Xva_s, yva_s = X_val, y_val

    mi = mutual_info_classif(Xtr_s, ytr_s, random_state=seed)
    sc = StandardScaler().fit(Xtr_s)
    lr = LogisticRegression(class_weight="balanced", max_iter=1000, random_state=seed).fit(sc.transform(Xtr_s), ytr_s)
    lr_abs = np.abs(lr.coef_[0])

    hgb = HistGradientBoostingClassifier(max_iter=120, max_leaf_nodes=15, random_state=seed).fit(Xtr_s, ytr_s)
    perm = permutation_importance(hgb, Xva_s, yva_s, n_repeats=5, scoring="average_precision", random_state=seed)

    df = pd.DataFrame({
        "feature": feature_names,
        "mutual_info": np.round(mi, 6),
        "logistic_abs_coef": np.round(lr_abs, 6),
        "val_perm_ap_drop": np.round(perm.importances_mean, 6),
        "val_perm_ap_std": np.round(perm.importances_std, 6),
    }).sort_values("val_perm_ap_drop", ascending=False).reset_index(drop=True)
    return df
