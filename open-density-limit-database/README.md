# Running the code

## Repository layout
```
density-limit-prediction/
├── README.md                      # project overview and results
├── .gitignore
└── open-density-limit-database/
    ├── DL_DataFrame.csv           # dataset
    ├── requirements.txt
    ├── README.md                  # how to run the code
    ├── src/
    │   ├── explore_data.py        # events + normal discharges per day
    │   ├── preprocessing.py       # windows + day-based splits
    │   ├── baselines.py           # greenwald limit, logistic regression, boosted trees
    │   ├── models.py              # neural networks
    │   ├── cross_validate.py      # trains + tests every model
    │   ├── score_cv.py            # events caught, false alarms, warning time
    │   ├── visualise.py           # discharge vs day plot, example discharges
    │   ├── robustness_plots.py    # years, event days, greenwald overlap, alarm timing
    │   └── signal_checks.py       # which signals the trees need, how event days differ
    ├── outputs/                   # figures and result tables
    │   └── discharge_signals/     # example discharge plots
    └── archive/                   # old scripts that had issues
```

## Setup

From `open-density-limit-database/`, install the dependencies:

```bash
python -m pip install -r requirements.txt
```

Run all the commands below from the same folder.

## Running the models

See how many events and normal discharges there are per day:

```bash
python -m src.explore_data
```

Train and test the baselines, split by day and then by discharge:

```bash
python -m src.cross_validate --split day
python -m src.cross_validate --split discharge
```

Same for the neural networks (this will take a while!):

```bash
python -m src.cross_validate --split day --models cnn gru tcn
python -m src.cross_validate --split discharge --models cnn gru tcn
```

Then score everything:

```bash
python -m src.score_cv
```

Predictions are saved in `outputs/cv/` (not on GitHub), and the scores in `outputs/summary.csv`.

## Making the figures

Run these after the steps above:

```bash
python -m src.visualise
python -m src.robustness_plots
```

This one retrains the boosted trees many times, so it takes a few minutes. It does not need any of the earlier steps:

```bash
python -m src.signal_checks
```

| Script | Figures |
|---|---|
| `visualise.py` | `shot_vs_day.png`, example discharges |
| `robustness_plots.py` | `data_by_year.png`, `caught_by_day.png`, `greenwald_overlap.png`, `alarm_timing.png` |
| `signal_checks.py` | `signals_removed.png`, `event_days.png` |