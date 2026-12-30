"""Four plots and a table checking how far the split-by-day results can be trusted.

Run src.cross_validate --split day first (with the networks too, if you want them
in the table), then: python -m src.robustness_plots
"""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.cross_validate import PREDICTIONS_DIR
from src.preprocessing import PROJECT_ROOT, load_data
from src.visualise import MODEL_LABELS

BLUE, ORANGE, PALE, GREY = "#2a6fc4", "#eb6834", "#dde3ec", "#555555"
OUTPUT_DIR = PROJECT_ROOT / "outputs"


def finish(fig, axes, name):
    for ax in np.atleast_1d(axes):
        ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / name, dpi=200)
    plt.close(fig)
    print(f"Saved: {name}")


def plot_years(has_event):
    """Discharges per year, with and without a density limit"""
    years = has_event.index // 10_000_000 + 1900
    fig, axes = plt.subplots(2, 1, figsize=(8, 5), sharex=True)
    for ax, value, color, title in (
        (axes[0], 1, ORANGE, "Reached the density limit"),
        (axes[1], 0, BLUE, "Normal"),
    ):
        counts = pd.Series(years[has_event == value]).value_counts().sort_index()
        bars = ax.bar(counts.index, counts, 0.7, color=color)
        ax.bar_label(bars, fmt="{:,.0f}", padding=2)
        ax.set_title(f"{title} ({counts.sum():,} discharges)", loc="left", fontsize=11)
        ax.set_ylim(0, counts.max() * 1.2)
        ax.set_ylabel("Discharges")
    axes[1].set_xticks(range(2000, 2017, 2))
    axes[1].set_xlabel("Year")
    fig.suptitle("Density limit and normal discharges come from different years")
    finish(fig, axes, "data_by_year.png")


def get_alarms(has_event, model="boosting"):
    """One model's test windows, with alarms set the same way as in score_cv"""
    p = pd.read_csv(PREDICTIONS_DIR / f"day_{model}_w10_s1.csv.gz")
    p["event"] = p["discharge_ID"].map(has_event) == 1
    parts = []
    for _, fold in p.groupby("fold"):
        val = fold[(fold["part"] == "val") & ~fold["event"]]
        threshold = np.quantile(val.groupby("discharge_ID")["score"].max(), 0.98)
        test = fold[fold["part"] == "test"]
        parts.append(test.assign(alarm=test["score"] > threshold))
    return pd.concat(parts)


def plot_days(test, onset):
    """Events caught on each unseen experiment day"""
    events = onset[onset > 0].index
    caught_ids = test[(test["target"] == 1) & test["alarm"]]["discharge_ID"].unique()
    caught = pd.Series(np.isin(events, caught_ids), index=events)
    days = caught.groupby(events // 1000).agg(["sum", "size"])
    names = [
        pd.to_datetime(str(d + 19_000_000), format="%Y%m%d").strftime("%d %b %Y").lstrip("0")
        for d in days.index
    ]
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.barh(names, days["size"], 0.6, color=PALE, label="All events that day")
    ax.barh(names, days["sum"], 0.6, color=BLUE, label="Caught by boosted trees")
    for i, (c, n) in enumerate(days.itertuples(index=False)):
        ax.text(n + 0.2, i, f"{c} of {n}", va="center")
    ax.invert_yaxis()
    ax.set_xlim(0, days["size"].max() * 1.15)
    ax.set_xlabel("Density limit events")
    ax.set_title("Results vary a lot from one unseen day to another", pad=30)
    ax.legend(frameon=False, loc="lower center", bbox_to_anchor=(0.5, 1), ncols=2)
    finish(fig, ax, "caught_by_day.png")


def plot_greenwald(df, has_event, onset):
    """Greenwald fraction: normal peaks vs where the limit actually starts"""
    limit = df["plasma_current"] / (np.pi * df["minor_radius"] ** 2)
    df = df.assign(fraction=df["density"] / limit)
    normal = df[df["discharge_ID"].map(has_event) == 0]
    normal = normal.groupby("discharge_ID")["fraction"].max()
    start = df[df["density_limit_phase"] == 1].groupby("discharge_ID")["fraction"].first()
    start = start[onset[onset > 0].index]
    cutoff = normal.quantile(0.98)
    print(f"Median Greenwald fraction when the limit begins: {start.median():.2f}")
    print(f"Normal discharges that go above it: {100 * (normal > start.median()).mean():.0f}%")

    fig, axes = plt.subplots(2, 1, figsize=(8, 5), sharex=True)
    bins = np.arange(0, 1.01, 0.04)
    for ax, values, color, title in (
        (axes[0], normal, BLUE, "Normal discharges: highest value reached"),
        (axes[1], start, ORANGE, "Density limit discharges: value when the limit begins"),
    ):
        weights = np.full(len(values), 100 / len(values))
        ax.hist(values, bins, weights=weights, color=color, edgecolor="white", linewidth=1.5)
        ax.axvline(cutoff, color=GREY, ls="--", lw=1.5)
        ax.set_title(title, loc="left", fontsize=11)
        ax.set_ylabel("% of discharges")
    axes[0].text(cutoff + 0.01, axes[0].get_ylim()[1] * 0.75,
                 "Alarm cutoff\n(2% of normal\ndischarges above)", color=GREY, va="center")
    axes[1].set_xlabel("Density as a fraction of the Greenwald limit")
    axes[1].set_xlim(0, 1)
    fig.suptitle("Most density limits begin at values normal discharges also reach")
    finish(fig, axes, "greenwald_overlap.png")


def plot_timing(test, onset, bin_ms=50, longest_ms=400):
    """How often the alarm is on, by time left before the density limit"""
    events = test[test["event"]].copy()
    events["ms"] = (events["discharge_ID"].map(onset) - events["last_sample"]) * 10
    events = events[events["ms"] <= longest_ms]
    events["bin"] = (events["ms"] - 1) // bin_ms
    rate = events.groupby("bin").agg(alarm=("alarm", "mean"), n=("discharge_ID", "nunique"))
    normal = 100 * test[~test["event"]]["alarm"].mean()

    fig, ax = plt.subplots(figsize=(8, 4.5))
    x = -(rate.index + 0.5) * bin_ms
    ax.axvspan(-200, 0, color="#f1f4f9", zorder=0)
    bars = ax.bar(x, 100 * rate["alarm"], bin_ms * 0.88, color=BLUE)
    ax.bar_label(bars, fmt="%.0f%%", padding=2)
    ax.set_ylim(0, 100 * rate["alarm"].max() * 1.3)
    top = ax.get_ylim()[1]
    ax.text(-195, top * 0.97, "Window that counts as a warning", va="top", color=GREY)
    ax.text(-longest_ms, top * 0.97, f"Normal discharges: {normal:.1f}%", va="top", color=GREY)
    edges = np.arange(-longest_ms, 1, bin_ms)
    ax.set_xticks(edges, [str(-e) for e in edges])
    ax.set_xlim(-longest_ms - 5, 5)
    ax.set_xlabel("Time left before the density limit (ms)")
    ax.set_ylabel("% of windows with the alarm on")
    ax.set_title("Boosted trees: the alarm comes on more as the limit gets closer")
    finish(fig, ax, "alarm_timing.png")


def make_timing_table(has_event, onset):
    """For each model, how often the alarm is on close to the limit vs earlier"""
    visible = onset[onset > 0].index
    rows = []
    for model, label in MODEL_LABELS.items():
        if not (PREDICTIONS_DIR / f"day_{model}_w10_s1.csv.gz").exists():
            print(f"No split-by-day predictions for {model}, leaving it out of the table")
            continue

        test = get_alarms(has_event, model)
        events = test[test["discharge_ID"].isin(visible)]
        late = events[events["target"] == 1]  # last 200 ms before the limit
        early = events[events["target"] == 0]  # more than 200 ms before it
        rows.append(
            {
                "model": label.replace("\n", " "),
                "alarm_on_last_200ms_percent": round(100 * late["alarm"].mean(), 1),
                "alarm_on_earlier_percent": round(100 * early["alarm"].mean(), 1),
                "events_with_early_alarm": early[early["alarm"]]["discharge_ID"].nunique(),
                "events_with_earlier_data": early["discharge_ID"].nunique(),
            }
        )

    table = pd.DataFrame(rows)
    print(table.to_string(index=False))
    table.to_csv(OUTPUT_DIR / "alarm_timing.csv", index=False)
    print("Saved: alarm_timing.csv")


def main():
    df = load_data()
    df["sample"] = df.groupby("discharge_ID").cumcount()
    has_event = df.groupby("discharge_ID")["density_limit_phase"].max()
    onset = df[df["density_limit_phase"] == 1].groupby("discharge_ID")["sample"].first()
    test = get_alarms(has_event)

    plot_years(has_event)
    plot_days(test, onset)
    plot_greenwald(df, has_event, onset)
    plot_timing(test, onset)
    make_timing_table(has_event, onset)


if __name__ == "__main__":
    main()
