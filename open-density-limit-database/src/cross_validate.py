import argparse
import time

import numpy as np
import pandas as pd

from src.baselines import BASELINES, run_baseline
from src.preprocessing import (
    PROJECT_ROOT,
    folds_by_day,
    folds_by_discharge,
    load_data,
    make_windows,
)

NETWORKS = ["cnn", "tcn", "gru"]
PREDICTIONS_DIR = PROJECT_ROOT / "outputs" / "cv"


def run_model(name, X_train, y_train, X_val, y_val, X_test, seed, epochs):
    if name in BASELINES:
        return run_baseline(name, X_train, y_train, X_val, X_test, seed)

    # imported here so the baselines still run without tensorflow
    from src.models import run_network

    return run_network(name, X_train, y_train, X_val, y_val, X_test, seed, epochs)


def main():
    parser = argparse.ArgumentParser(
        description="Train and test models on the same splits."
    )
    parser.add_argument("--split", choices=["day", "discharge"], default="day")
    parser.add_argument(
        "--models", nargs="+", choices=BASELINES + NETWORKS, default=BASELINES
    )
    parser.add_argument("--window", type=int, default=10, help="samples of history")
    parser.add_argument("--horizon", type=int, default=20, help="samples to look ahead")
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--seed", type=int, default=1)
    args = parser.parse_args()

    PREDICTIONS_DIR.mkdir(parents=True, exist_ok=True)

    df = load_data()
    has_event = df.groupby("discharge_ID")["density_limit_phase"].max()
    ids, has_event = has_event.index.to_numpy(), has_event.to_numpy()

    X, y, discharge_ids, last_samples = make_windows(df, args.window, args.horizon)
    print(f"{len(X)} windows, {y.sum()} positive")
    print(f"Usable events: {len(np.unique(discharge_ids[y == 1]))}")

    # normal windows next to each other are almost the same, so only train on every 3rd
    use_for_training = (y == 1) | (last_samples % 3 == 0)

    if args.split == "day":
        make_folds = folds_by_day
    else:
        make_folds = folds_by_discharge

    for name in args.models:
        start = time.time()
        results = []

        for i, (train_ids, val_ids, test_ids) in enumerate(
            make_folds(ids, has_event, args.seed)
        ):
            train = np.isin(discharge_ids, train_ids) & use_for_training
            val = np.isin(discharge_ids, val_ids)
            test = np.isin(discharge_ids, test_ids)

            val_scores, test_scores = run_model(
                name,
                X[train],
                y[train],
                X[val],
                y[val],
                X[test],
                args.seed + i,
                args.epochs,
            )

            for part, rows, scores in [
                ("val", val, val_scores),
                ("test", test, test_scores),
            ]:
                result = pd.DataFrame()
                result["discharge_ID"] = discharge_ids[rows]
                result["last_sample"] = last_samples[rows]
                result["target"] = y[rows]
                result["score"] = scores
                result["part"] = part
                result["fold"] = i
                results.append(result)

        file_name = f"{args.split}_{name}_w{args.window}_s{args.seed}.csv.gz"
        pd.concat(results).to_csv(PREDICTIONS_DIR / file_name, index=False)
        print(f"{name}: finished in {time.time() - start:.0f} s")


if __name__ == "__main__":
    main()
