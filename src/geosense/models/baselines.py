from __future__ import annotations
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier

def logistic_baseline(seed=42, class_weight="balanced", max_iter=2000):
    return make_pipeline(
        SimpleImputer(strategy="median", add_indicator=True),
        StandardScaler(),
        LogisticRegression(
            random_state=seed, class_weight=class_weight,
            max_iter=max_iter, solver="lbfgs"
        )
    )

def histogram_gradient_boosting(seed=42, max_iter=200, learning_rate=0.08, max_leaf_nodes=15):
    return make_pipeline(
        SimpleImputer(strategy="median"),
        HistGradientBoostingClassifier(
            random_state=seed, max_iter=max_iter,
            learning_rate=learning_rate, max_leaf_nodes=max_leaf_nodes
        )
    )
