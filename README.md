# Density Limit Prediction

## My Aims
I was interested in seeing whether I could train models to accurately predict density limits using recent plasma measurements. I have drawn Alcator C-Mod tokamak data from the [**MIT Open Density Limit Database**](https://github.com/MIT-PSFC/open_density_limit_database) which was released to the public for pedagogical purposes. Andrew D. Maris included `demo.ipynb` in the repo which supports the investigation of time-point stability classification through the use of a linear support vector machine (SVM). I have drawn on this notebook to build and compare (simple) neural networks from (even simpler) baselines.


## Attribution
Citation: Maris, A. D., Rea, C., Trevisan, G. L., & the Alcator C-Mod Team. The Open Density Limit Database. MIT Plasma Science and Fusion Center (2025).

## (Brief) Background 
- Fusion power density scales as $n^2$ at fixed temperature, so tokamaks benefit from operating at high density.
- However, excessively high density cools the plasma edge and increases radiative losses. 
- The current profile then contracts, which can destabilize MHD modes and trigger a disruption.
- The Greenwald limit is widely used as an empirical estimate of the operating boundary [1]:
$$
n_G = \frac{I_p}{\pi a^2}

$$
  where $n_G$ is the line-averaged density limit ($10^{20}\ \text{m}^{-3}$), $I_p$ is the plasma current (MA), and $a$ is the minor radius (m).

- This scaling omits heating power, impurity content, and edge conditions, and plasmas can exceed it or disrupt below it.

[1] M. Greenwald, "Density limits in toroidal plasmas," *Plasma Phys. Control. Fusion* **44**, R27 (2002).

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
* 73 discharges that reach the density limit. in 73 of them the start is visible, and 5 are already in the density limit phase when the data begins.
* `discharge_ID` identifies a complete discharge, while `time` gives the sample time within it.

## Prediction Task
- Positive target is defined as `density_limit_phase==1`
- Input: Previous 10 samples for the six signals (~100ms). This allows enough history and usable events.

| History (ms) | Usable events (of 73) |
|---|---|
| 500 | 26 |
| 300 | 34 |
| 200 | 51 |
| 100 | 66 |
| 50 | 68 |

- Target: Positive if the density-limit phase begins in the next 20 samples (~200ms). This balances the tradeoff between giving more response time and detecting weaker signs that an event will occur.
- Exclude windows in the density-limit phase because spotting a density limit event that has started is much easier, and it is already too late to be a warning.

## Method

### 1. Splitting by day

Discharges from the same day often share settings, so whole days should be kept together. There are 8 rounds, one for each day with density-limit events:

| Set | Event days | Normal days |
|---|---|---|
| Test | 1 | 1/8 |
| Validation | 2 | 2/8 |
| Training | 5 | 5/8 |

Every discharge should be tested exactly once, by a model that has not seen its day (and thus the "fingerprint" settings) before. 

### 2. Making windows

Each discharge is cut into overlapping 100 ms windows that move forward one sample (~10 ms) at a time. Because neighbouring normal windows are nearly identical, only every third one is used for training to cut down on training time. All positive windows are kept, because they are rare, and all windows are kept for validation and testing.

### 3. Models

All models use the same splits:

- **Greenwald limit:** no training. The score is the Greenwald fraction, using the latest density, plasma current and minor radius:

$$
f_G = \frac{n}{I_p / (\pi a^2)}
$$

- **Logistic regression -** uses the logarithm of the latest value of each signal, plus how much it changed across the full window and across its last 5 samples. With logarithms, a weighted sum becomes a power law, the same form as the Greenwald limit.
- **Boosted trees -** use the same inputs, but can learn thresholds and combinations of signals.
- **CNN -** two convolutional layers that look for short patterns in the signals (e.g. sudden rise in density)
- **TCN -** four blocks of dilated convolutions over longer histories.
- **GRU -** two recurrent layers that read each window in time order, and remember what came before.


| Network | Structure | Parameters |
|---|---|---|
| CNN | 2 convolutional layers (32, 64 filters) → average over time → dense layer | ~9,700 |
| GRU | 2 recurrent layers (64, 32 units) → dense layer | ~24,300 |
| TCN | 4 residual blocks with dilations 1, 2, 4, 8 → last time step → dense layer | ~59,200 |



### 4. Training

- The inputs to the logistic regression and neural networks are scaled using training data only.
- Positive windows are rare, so they are given more weight in the logistic regression and neural networks.
- The neural networks train for up to 25 epochs. They stop early if validation PR AUC has not improved for 5 epochs, to limit overfitting , and the best version is kept.
- I used PR AUC because it focuses on the rare positive windows. Accuracy would look high even for a model that never predicted an event.

### 5. Setting the alarm

A discharge raises an alarm if any of its windows scores above a threshold. In each round, the threshold is set so that about 2% of normal validation discharges raise a false alarm. It is then applied unchanged to the test day. This puts all the models on the same footing, so that number of events caught is a worthwhile comparison.

### 6. Evaluating the models

**1. Events caught -** discharges with an alarm in the 200 ms before the density limit begins, out of 73.

**2. False alarms -** the percentage of normal discharges with at least one alarm.

**3. Warning time -** the median time between the first alarm in that 200 ms and the start of the density limit.

I scored by discharge because one discharge contains multiple windows, so a low false alarm rate per window may still mean many interrupted discharges. What matters in reality is whether a discharge gets a correct warning. 

Alarms more than 200 ms before an event are not counted as either caught or false.

## Results

![Events caught when splitting by discharge and by day](open-density-limit-database/outputs/shot_vs_day.png)
Note: I only ran each model with one random seed, so small differences between models might not mean much.

Events caught out of 73, with the false alarm rate on normal discharges in brackets:

| Model | Split by discharge | Split by day | Median warning (split by day) |
|---|---|---|---|
| Greenwald limit | 3 (2.0%) | 2 (2.2%) | 55 ms |
| Logistic regression | 8 (1.8%) | 12 (3.4%) | 45 ms |
| Boosted trees | 65 (2.1%) | 41 (2.5%) | 140 ms |
| CNN | 61 (2.3%) | 22 (3.3%) | 135 ms |
| TCN | 62 (2.7%) | 21 (3.1%) | 190 ms |
| GRU | 54 (2.0%) | 21 (1.9%) | 60 ms |

Clearly, splitting by day makes a big difference, because when days are shared, the boosted trees and networks catch many more events, suggesting that a large part of the original success came from models reecognising the day. The neural networks do not beat the boosted trees. A problem may be that 78 density limit discharges may not be enough data for the networks to accurately learn from. The Greenwald limit catches the fewest number of events here, because many discharges reach the density limit well below it. 

I think these are the main limitarions: the events are all from 2000-2009, yet the majority of the normal discharges are from 2014-2016. The models could still be picking up on differences between those years, even when I split by day. Furthermore, there are only 8 event days, and the results vary a lot between them. 7/73 events start too early to have 100 ms of history, so they count as missed.

I do not think that better architectures alone would beat the trees. They could potentially close the gap, but the only events they have to learn from are from 8 days, so a bigger network would mostly have more room to memorise those days. If anything, I think the networks should be smaller, since the TCN was originally designed for 500 ms of history and now only sees 100 ms. The comparison is also not completely fair yet, because the trees are given how much each signal changed, while the networks have to work that out from the raw signals. Next, I would like to give the networks the same inputs as the trees, add the Greenwald fraction, and average over several random seeds. More event days would probably help the most, but that would require a different dataset.