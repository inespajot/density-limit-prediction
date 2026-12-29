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
    │   └── visualise.py           # plots
    ├── outputs/
    │   ├── summary.csv
    │   ├── shot_vs_day.png
    │   └── discharge_signals/     # example discharge plots
    └── archive/                   # old scripts that had issues
```

## Running the models
Required downloads: Python, NumPy, pandas, scikit-learn, Matplotlib, TensorFlow/Keras.

From `open-density-limit-database/`, install the dependencies:

```bash
python -m pip install -r requirements.txt
```

See how many events and normal discharges there are per day:

```bash
python -m src.explore_data
```

Train and test the baselines, split by day:

```bash
python -m src.cross_validate --split day
```

Same for the neural networks (this will take a while!):

```bash
python -m src.cross_validate --split day --models cnn gru tcn
```

Use `--split discharge` instead to compare with splitting by discharge only, no day involved:

Then score everything and make the plots:

```bash
python -m src.score_cv
python -m src.visualise
```

Predictions are saved in `outputs/cv/` (not on GitHub), and the scores in `outputs/summary.csv`.