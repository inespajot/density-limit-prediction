from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold, train_test_split

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = PROJECT_ROOT / "DL_DataFrame.csv"

features = [
    "density",
    "plasma_current",
    "elongation",
    "minor_radius",
    "toroidal_B_field",
    "triangularity",
]


def load_data():
    """Load the csv sorted by discharge and time"""

    return pd.read_csv(DATA_PATH).sort_values(["discharge_ID", "time"])


def run_day(discharge_ids):
    """Get the experiment day (IDs look like 1YYMMDD + 3 digit shot number)"""

    return discharge_ids // 1000


def make_windows(df, window_size, forecast_horizon):
    """Convert discharges into forecasting windows.

    Returns:
        X: Array shaped (n_windows, window_size, n_features).
        y: 1 if the density limit starts within the forecast horizon.
        discharge_ids: Discharge ID for each window.
        last_samples: Index of the final input sample in its discharge.
    """
    X, y, discharge_ids, last_samples = [], [], [], []

    for discharge_id, shot in df.groupby("discharge_ID", sort=True):
        signals = shot[features].to_numpy(np.float32)
        labels = shot["density_limit_phase"].to_numpy()

        # goes right to the end of the shot, my old version cut off the last 0.2s
        for end in range(window_size, len(shot)):
            # already in the density limit, too late to warn
            if labels[end - 1] == 1:
                continue

            X.append(signals[end - window_size : end])
            y.append(int(labels[end : end + forecast_horizon].any()))
            discharge_ids.append(discharge_id)
            last_samples.append(end - 1)

    return (
        np.asarray(X),
        np.asarray(y),
        np.asarray(discharge_ids),
        np.asarray(last_samples),
    )


def folds_by_day(ids, has_event, seed):
    """Split by experiment day so no day is in both training and testing.

    One round per event day: test on it, validate on the next two, train on the rest.
    """
    days = run_day(ids)
    rng = np.random.default_rng(seed)

    # shuffle the event days and normal days separately
    event_days = np.unique(days[has_event == 1])
    normal_days = np.setdiff1d(days, event_days)
    event_days = rng.permutation(event_days)
    normal_days = rng.permutation(normal_days)

    n_rounds = len(event_days)
    normal_groups = np.array_split(normal_days, n_rounds)

    for i in range(n_rounds):
        # next two rounds are used for validation (wraps around at the end)
        j = (i + 1) % n_rounds
        k = (i + 2) % n_rounds

        test_days = np.append(normal_groups[i], event_days[i])
        val_days = np.concatenate(
            [normal_groups[j], normal_groups[k], [event_days[j], event_days[k]]]
        )

        is_test = np.isin(days, test_days)
        is_val = np.isin(days, val_days)
        yield ids[~is_test & ~is_val], ids[is_val], ids[is_test]


def folds_by_discharge(ids, has_event, seed, n_folds=5):
    """Old way of splitting, only here to compare against"""
    splitter = StratifiedKFold(n_folds, shuffle=True, random_state=seed)

    for i, (rest, test) in enumerate(splitter.split(ids, has_event)):
        train, val = train_test_split(
            rest, test_size=0.2, stratify=has_event[rest], random_state=seed + i
        )
        yield ids[train], ids[val], ids[test]
