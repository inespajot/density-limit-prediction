"""Check which signals the boosted trees need, and how the event days differ.

Run from open-density-limit-database/ (takes a few minutes):
    python -m src.signal_checks
"""

import argparse

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.baselines import build_baseline, summarise_windows
from src.preprocessing import (
    PROJECT_ROOT,
    features,
    folds_by_day,
    load_data,
    make_windows,
)

OUTPUT_DIR = PROJECT_ROOT / "outputs"
BLUE, ORANGE, PALE, GREY = "#2a6fc4", "#eb6834", "#a9b4c4", "#555555"
WINDOW, HORIZON = 10, 20

LABELS = {
    "density": "Density",
    "plasma_current": "Plasma current",
    "elongation": "Elongation",
    "minor_radius": "Minor radius",
    "toroidal_B_field": "Toroidal field",
    "triangularity": "Triangularity",
}

# summarise_windows gives 6 latest values, 6 window changes, 6 recent changes
N = len(features)
CONFIGS = {"All signals": []}
for i, feature in enumerate(features):
    CONFIGS[f"Without {LABELS[feature].lower()}"] = [i, i + N, i + 2 * N]
current = features.index("plasma_current")
CONFIGS["Without change in current"] = [current + N, current + 2 * N]


def count_caught(data, seed, dropped):
    """Retrain without some inputs, and return the events caught on unseen days"""
    S, y, discharge_ids, last_samples, ids, has_event = data
    keep = np.setdiff1d(np.arange(S.shape[1]), dropped)
    use = (y == 1) | (last_samples % 3 == 0)
    normal = np.isin(discharge_ids, ids[has_event == 0])
    caught = []

    for i, (train_ids, val_ids, test_ids) in enumerate(
        folds_by_day(ids, has_event, seed)
    ):
        train = np.isin(discharge_ids, train_ids) & use
        val = np.isin(discharge_ids, val_ids) & normal
        test = np.isin(discharge_ids, test_ids) & (y == 1)

        model = build_baseline("boosting", seed + i)
        model.fit(S[train][:, keep], y[train])

        # same alarm rule as score_cv
        val_scores = pd.Series(model.predict_proba(S[val][:, keep])[:, 1])
        threshold = np.quantile(val_scores.groupby(discharge_ids[val]).max(), 0.98)
        alarm = model.predict_proba(S[test][:, keep])[:, 1] > threshold
        caught += list(np.unique(discharge_ids[test][alarm]))

    return np.array(caught)


def compare_signals(data, seeds):
    rows = []
    for seed in seeds:
        for name, dropped in CONFIGS.items():
            caught = count_caught(data, seed, dropped)
            rows.append(
                {
                    "seed": seed,
                    "inputs": name,
                    "caught": len(caught),
                    "caught_6_aug_2009": int((caught // 1000 == 1090806).sum()),
                }
            )
        print(f"Finished split {seed}")
    return pd.DataFrame(rows)


def describe_events(df):
    """Greenwald fraction at each event, and the change in current before it"""
    limit = df["plasma_current"] / (np.pi * df["minor_radius"] ** 2)
    df = df.assign(fraction=df["density"] / limit)
    rows = []
    for discharge_id, shot in df.groupby("discharge_ID"):
        labels = shot["density_limit_phase"].to_numpy()
        if labels.max() == 0 or labels[0] == 1:
            continue
        start = labels.argmax()
        change = np.nan
        if start >= WINDOW:
            ip = shot["plasma_current"].to_numpy()
            change = 100 * (ip[start - 1] / ip[start - WINDOW] - 1)
        rows.append(
            {
                "discharge_ID": discharge_id,
                "day": discharge_id // 1000,
                "greenwald_fraction": shot["fraction"].iloc[start],
                "current_change_percent": change,
            }
        )
    return pd.DataFrame(rows)


def style(ax):
    ax.spines[["top", "right"]].set_visible(False)


def plot_signals(results):
    order = results.groupby("inputs")["caught"].mean().drop("All signals")
    order = ["All signals", *order.sort_values().index]
    fig, ax = plt.subplots(figsize=(8, 4.6), layout="constrained")
    for i, name in enumerate(order):
        values = results.loc[results["inputs"] == name, "caught"]
        color = ORANGE if name == "All signals" else BLUE
        offsets = np.linspace(-0.2, 0.2, len(values)) if len(values) > 1 else [0]
        ax.scatter(values, i + np.array(offsets), s=22, color=PALE, zorder=2)
        ax.plot([values.mean()] * 2, [i - 0.33, i + 0.33], color=color, lw=3.5)
    reference = results.loc[results["inputs"] == "All signals", "caught"].mean()
    ax.axvline(reference, color=ORANGE, ls="--", lw=1, zorder=0)
    ax.set_yticks(range(len(order)), order)
    ax.invert_yaxis()
    ax.set_xlim(0, 60)
    ax.set_xlabel("Events caught on unseen days, out of 73\n(dots: different day splits; bars: mean)")
    ax.set_title("The trees lose most without current or density", loc="left")
    style(ax)
    fig.savefig(OUTPUT_DIR / "signals_removed.png", dpi=200)
    return fig


def plot_event_days(events):
    days = sorted(events["day"].unique())
    names = [
        pd.to_datetime(str(d + 19_000_000), format="%Y%m%d").strftime("%d %b %Y").lstrip("0")
        for d in days
    ]
    fig, axes = plt.subplots(1, 2, figsize=(9, 4.6), sharey=True, layout="constrained")
    for ax, column, label in (
        (axes[0], "greenwald_fraction", "Greenwald fraction when the limit begins"),
        (axes[1], "current_change_percent", "Change in current over the last 100 ms (%)"),
    ):
        for i, day in enumerate(days):
            values = events.loc[events["day"] == day, column].dropna().sort_values()
            offsets = np.linspace(-0.25, 0.25, len(values)) if len(values) > 1 else [0]
            color = ORANGE if day == 1090806 else BLUE
            ax.scatter(values, i + np.array(offsets), s=20, color=color, alpha=0.55, lw=0)
            ax.plot([values.median()] * 2, [i - 0.36, i + 0.36], color=color, lw=3)
        ax.set_xlabel(label)
        style(ax)
    axes[0].set_yticks(range(len(days)), names)
    axes[0].invert_yaxis()
    axes[0].set_xlim(0.3, 0.9)
    axes[1].axvline(0, color=GREY, lw=0.8, zorder=0)
    fig.suptitle("Event days differ from each other (dots: events; bars: medians)")
    fig.savefig(OUTPUT_DIR / "event_days.png", dpi=200)
    return fig


def main():
    parser = argparse.ArgumentParser(description="Check signals and event days.")
    parser.add_argument("--seeds", nargs="+", type=int, default=[1, 2, 3, 4, 5])
    args = parser.parse_args()

    df = load_data()
    has_event = df.groupby("discharge_ID")["density_limit_phase"].max()
    X, y, discharge_ids, last_samples = make_windows(df, WINDOW, HORIZON)
    data = (
        summarise_windows(X), y, discharge_ids, last_samples,
        has_event.index.to_numpy(), has_event.to_numpy(),
    )

    results = compare_signals(data, args.seeds)
    print(results.groupby("inputs", sort=False)["caught"].agg(["mean", "min", "max"]))
    results.to_csv(OUTPUT_DIR / "signals_removed.csv", index=False)
    plot_signals(results)

    events = describe_events(df)
    medians = events.groupby("day")[["greenwald_fraction", "current_change_percent"]]
    print(medians.median().round(2))
    plot_event_days(events)


if __name__ == "__main__":
    main()
