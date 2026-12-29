# Density Limit Prediction

The aim of this project is to predict density limit using recent plasma measurements. I have drawn data from data from the [**MIT Open Density Limit Database**](https://github.com/MIT-PSFC/open_density_limit_database) which was released to the public for pedagogical purposes. Andrew D. Maris included `demo.ipynb` in the repo which supports the investigation of time-point stability classification throught the use of a linear support vector machine (SVM). I have drawn on this notebook and made a few changes to the code to produce `lvsm.py` and use it as a baseline to compare my three ML models to. I have worked on a 1D convolutional neural network (CNN), a temporal convolutional network (TCN), and a gated recurrent unit network (GRU). 

## (Brief) Background 
- Excessively high density can lead to radiative instabilities and disruptions. 
- The Greenwald limit is widely used as an empirical estimate of the operating boundary. 
- Data-driven boundaries could identify density-limit behaviour accurately and support real-time avoidance.

## Dataset

The file `DL_DataFrame.csv` includes:
* 264,385 timepoints from 2,333 discharges
* A ~0.01s sampling period 
* 6 input signals:
  * `density`
  * `plasma_current`
  * `elongation`
  * `minor_radius`
  * `toroidal_B_field`
  * `triangularity`
* Typical discharge lasts 1.18s
* Binary target: `density_limit_phase` x &isin; {0,1}
* 3, 598 positive (`density_limit_phase ==1`) timepoints (~1.36% of the data)
* 73 discharges containing an observed transition to positive phase
* `discharge_ID` identifies a complete discharge, while `time` gives the sample time within it.

## Attribution
Citation: Maris, A. D., Rea, C., Trevisan, G. L., & the Alcator C-Mod Team. The Open Density Limit Database. MIT Plasma Science and Fusion Center (2025).


## Prediction Task
- Previous 50 samples of all six signals are fed as one model input (equivalent to ~0.5s of history).
- A positive target is defined when `density_limit_phase==1` anywhere in the following 20 samples (~0.2s into the future).
- All windows whose final input sample is already in the density-limit-phase are excluded.
- It was designed to be an early-warning task rather than a detection of an event that had already begun. 
- The window is advanced one sample at a time (to preserve temporal resolution, within the tradeoff that neighbouring examples overlap substantially).

## Experimental design choices

- **Split by discharge**: This prevents identical neighbouring timepoints from leaking between training and evaluation data. 
- **Stratified Splitting**: This allows rare positive discharges to be included in every subset. 
- **70/10/20 train-validation-test split**
- **Class weighting**: Positive windows receive a larger training weight because density-limit events are rare. The weight is calculated from the negative-to-positive ratio in the training set.
- **Recall-first threshold selection**: Among thresholds achieving at least 95% validation recall, the code chooses the one with the highest precision. This is selected on validation data.
- **PR AUC for early-stopping**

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
    │   └── shot_vs_day.png
    └── archive/                   # old scripts that had issues
```      

## Running the models
Required downloads: Python, NumPy, pandas, scikit-learn, Matplotlib, TensorFlow/Keras.

From `open-density-limit-database/`, install the dependencies:

```bash
python -m pip install -r requirements.txt
```

Then run a quick screening experiment from a YAML configuration:

```bash
python -m src.train --config configs/cnn_quick.yaml
```

Each run saves its model, fitted scaler, training history, configuration, and
evaluation metrics under `outputs/experiments/<run_name>/`. A repeated
`run_name` is rejected so previous results cannot be overwritten.

Quick configurations use validation metrics and leave the test set untouched.
After choosing a final configuration, set `evaluation.run_test: true`, give the
run a new name, and run it at full resolution. The included `cnn_final.yaml`
shows this format.

Compare all completed experiments with:

```bash
python -m src.compare
```

This prints a table ranked by validation PR AUC and writes the complete table to
`outputs/experiment_summary.csv`.
