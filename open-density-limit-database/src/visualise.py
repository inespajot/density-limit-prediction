import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.preprocessing import PROJECT_ROOT, load_data

OUTPUT_DIR = PROJECT_ROOT / "outputs" / "discharge_signals"

SIGNALS = [
    "density",
    "plasma_current",
    "toroidal_B_field",
    "density_limit_phase",
]


def plot_discharge(shot: pd.DataFrame, shot_id: int | str) -> None:
    """Create and save signal plots for one discharge."""
    shot = shot.sort_values("time")

    fig, axes = plt.subplots(
        nrows=len(SIGNALS),
        ncols=1,
        figsize=(10, 8),
        sharex=True,
    )

    for ax, signal in zip(axes, SIGNALS):
        ax.plot(shot["time"], shot[signal])
        ax.set_ylabel(signal)

    axes[-1].set_xlabel("time")
    fig.suptitle(f"Discharge {shot_id}")
    fig.tight_layout()

    output_path = OUTPUT_DIR / f"discharge_{shot_id}_signals.png"
    fig.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(fig)

    print(f"Saved: {output_path}")


MODEL_LABELS = {
    "greenwald": "Greenwald\nlimit",
    "logistic": "Logistic\nregression",
    "boosting": "Boosted\ntrees",
    "cnn": "CNN",
    "tcn": "TCN",
    "gru": "GRU",
}


def plot_shot_vs_day(window=10, seed=1) -> None:
    """Bar chart of events caught, split by discharge vs by day"""

    summary = pd.read_csv(PROJECT_ROOT / "outputs" / "summary.csv")
    summary = summary[(summary["window"] == window) & (summary["seed"] == seed)]
    caught = summary.pivot(index="model", columns="split", values="events_caught")
    caught = caught.reindex([m for m in MODEL_LABELS if m in caught.index])
    total = summary["events_total"].iloc[0]

    fig, ax = plt.subplots(figsize=(8, 4.5))
    x, width = np.arange(len(caught)), 0.38
    for offset, split, label, color in (
        (-width / 2, "discharge", "Split by discharge (same days in training)", "#b8c4d6"),
        (width / 2, "day", "Split by day (unseen days)", "#1f4e8c"),
    ):
        if split in caught:
            bars = ax.bar(x + offset, caught[split], width, label=label, color=color)
            ax.bar_label(bars, fmt="%.0f", padding=2)

    ax.set_xticks(x, [MODEL_LABELS[m] for m in caught.index])
    ax.set_ylim(0, total * 1.2)
    ax.set_ylabel(f"Events caught (of {total})")
    ax.set_title("Most models catch far fewer events on experiment days they have not seen")
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, loc="upper left")
    fig.tight_layout()

    output_path = PROJECT_ROOT / "outputs" / "shot_vs_day.png"
    fig.savefig(output_path, dpi=200)
    plt.close(fig)
    print(f"Saved: {output_path}")


def main() -> None:
    """Make the bar chart and plot the first three discharges"""
    plot_shot_vs_day()

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    df = load_data()
    for shot_id in df["discharge_ID"].drop_duplicates().head(3):
        plot_discharge(df[df["discharge_ID"] == shot_id], shot_id)


if __name__ == "__main__":
    main()
