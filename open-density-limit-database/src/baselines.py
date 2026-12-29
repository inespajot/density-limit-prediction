import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src.preprocessing import features

baselines = ["greenwald", "logistic", "boosting"]


def greenwald_fraction(X):
    """Greenwald limit at the last sample of each window"""

    latest = X[:, -1]
    density = latest[:, features.index("density")]
    current = latest[:, features.index("plasma_current")]
    radius = latest[:, features.index("minor_radius")]

    greenwald_limit = current / (np.pi * radius**2)
    return density / greenwald_limit


def summarise_windows(X):
    """Turn each window into latest values + how much they changed"""

    # logs so that logistic regression is basically fitting a power law
    logs = np.log(np.clip(np.abs(X), 1e-4, None))
    latest = logs[:, -1]
    recent = min(5, X.shape[1])

    window_change = latest - logs[:, 0]
    recent_change = latest - logs[:, -recent]

    return np.concatenate([latest, window_change, recent_change], axis=1)


def build_baseline(name, seed):
    if name == "logistic":
        return make_pipeline(
            StandardScaler(),
            LogisticRegression(C=0.1, class_weight="balanced", max_iter=2000),
        )

    if name == "boosting":
        return HistGradientBoostingClassifier(
            max_iter=150,
            learning_rate=0.05,
            max_leaf_nodes=8,
            min_samples_leaf=100,
            l2_regularization=5,
            random_state=seed,
        )

    raise ValueError(f"Unsupported baseline {name!r}")


def run_baseline(name, X_train, y_train, X_val, X_test, seed):
    """Fit baseline and score the validation and test windows"""

    if name == "greenwald":
        return greenwald_fraction(X_val), greenwald_fraction(X_test)

    model = build_baseline(name, seed)
    model.fit(summarise_windows(X_train), y_train)

    val_scores = model.predict_proba(summarise_windows(X_val))[:, 1]
    test_scores = model.predict_proba(summarise_windows(X_test))[:, 1]

    return val_scores, test_scores