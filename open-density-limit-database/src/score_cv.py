import argparse

import numpy as np
import pandas as pd

from src.cross_validate import PREDICTIONS_DIR
from src.preprocessing import PROJECT_ROOT, load_data

SAMPLE_MS = 10  # time between samples


def score_predictions(predictions, has_event, onset, allowed_false_alarms):
    """Count events caught and false alarms per discharge for one model"""

    caught = 0
    false_alarms = 0
    warning_times = []
    is_event = predictions["discharge_ID"].map(has_event) == 1

    for _, fold in predictions.groupby("fold"):
        event = is_event.loc[fold.index]
        val = fold["part"] == "val"
        test = fold["part"] == "test"

        # pick threshold on validation so only ~2% of normal discharges set it off
        val_peaks = fold[val & ~event].groupby("discharge_ID")["score"].max()
        threshold = np.quantile(val_peaks, 1 - allowed_false_alarms)

        # then use the same threshold on the test discharges
        test_peaks = fold[test & ~event].groupby("discharge_ID")["score"].max()
        false_alarms += (test_peaks > threshold).sum()

        # events caught = alarm in the 0.2s before the density limit
        alarms = fold[test & (fold["target"] == 1) & (fold["score"] > threshold)]
        first_alarm = alarms.groupby("discharge_ID")["last_sample"].min()
        caught += len(first_alarm)
        warning_times += list((onset[first_alarm.index] - first_alarm) * SAMPLE_MS)

    return {
        "events_caught": caught,
        "events_total": int((onset > 0).sum()),
        "false_alarm_percent": round(100 * false_alarms / (has_event == 0).sum(), 1),
        "median_warning_ms": np.median(warning_times) if warning_times else np.nan,
    }


def main():
    parser = argparse.ArgumentParser(description="Score the saved predictions.")
    parser.add_argument(
        "--false-alarms",
        type=float,
        default=0.02,
        help="fraction of normal validation discharges allowed to raise an alarm",
    )
    args = parser.parse_args()

    df = load_data()
    df["sample"] = df.groupby("discharge_ID").cumcount()
    has_event = df.groupby("discharge_ID")["density_limit_phase"].max()
    onset = df[df["density_limit_phase"] == 1].groupby("discharge_ID")["sample"].first()

    rows = []
    for path in sorted(PREDICTIONS_DIR.glob("*.csv.gz")):
        split, model, window, seed = path.name.removesuffix(".csv.gz").split("_")
        predictions = pd.read_csv(path)
        rows.append(
            {
                "split": split,
                "model": model,
                "window": int(window[1:]),
                "seed": int(seed[1:]),
                **score_predictions(predictions, has_event, onset, args.false_alarms),
            }
        )

    if not rows:
        raise SystemExit("No predictions found. Run src.cross_validate first.")

    summary = pd.DataFrame(rows)
    print(summary.to_string(index=False))
    summary.to_csv(PROJECT_ROOT / "outputs" / "summary.csv", index=False)


if __name__ == "__main__":
    main()
