# Density Limit Prediction

## My Aims
I was interested in seeing whether I could train models to accurately predict density limits using recent plasma measurements. I have drawn Alcator C-Mod tokamak data from the [**MIT Open Density Limit Database**](https://github.com/MIT-PSFC/open_density_limit_database) which was released to the public for pedagogical purposes. Andrew D. Maris included `demo.ipynb` in the repo which supports the investigation of time-point stability classification through the use of a linear support vector machine. I have drawn on this notebook to build and compare (simple) boosted trees and neural networks from (even simpler) baselines. Boosted trees caught the most events, but their performance dropped sharply on unseen days: from 65 of 73 events when training and testing shared days, to 41 of 73 when they did not. Every density limit discharge is from 2000-2009, while almost all the normal ones are from 2014-2016, so the models may be partly recognising the era.


## Attribution
Citation: Maris, A. D., Rea, C., Trevisan, G. L., & the Alcator C-Mod Team. The Open Density Limit Database. MIT Plasma Science and Fusion Center (2025).

## (Brief) Background 
Fusion power density scales as $n^2$ at fixed temperature, so tokamaks benefit from operating at high density. However, pushing the density too high can end the discharge, because radiated power scales roughly as $P_{\text{rad}} \sim n_e n_Z L_Z(T_e)$, so raising the density increases losses and cools the plasma edge.  For light impurities, the cooling rate $L_Z$ can increase as the edge cools, so the process can run away. A colder edge is more resistive, so the current channel shrinks. This steepens the current gradient near the $q=2$ surface, which can destabilise tearing modes and trigger a disruption. The Greenwald limit is widely used as an empirical estimate of the operating boundary [1]:

```math
n_G = \frac{I_p}{\pi a^2}
```

  where $n_G$ is the line-averaged density limit ($10^{20}\ \text{m}^{-3}$), $I_p$ is the plasma current (MA), and $a$ is the minor radius (m). This scaling omits heating power, impurity content, and edge conditions, so that plasmas can exceed it or disrupt below it. That makes the question of whether other signals can predict the density limit an important one.

## Dataset

The file `DL_DataFrame.csv` includes:
* 264,385 timepoints from 2,333 discharges
* A ~0.01s sampling period 
* 6 input signals:
  * `density` - drives radiation and edge cooling
  * `plasma_current`, `minor_radius` - set the average current density
  * `elongation`, `toroidal_B_field`,`triangularity` - affect the safety factor $q$ and thus the magnetohydrodynamic stability.

None of these signals directly measure the edge temperature or radiated power, so the models will only "see" edge collapses indirectly.

* Typical discharge lasts 1.18s
* Binary target: `density_limit_phase` x &isin; {0,1}
* 3,598 positive (`density_limit_phase ==1`) timepoints (~1.36% of the data)
* 78 discharges that reach the density limit. In 73 of them the start is visible, and 5 are already in the density limit phase when the data begins.
* `discharge_ID` identifies a complete discharge, while `time` gives the sample time within it.
* All 78 density limit discharges are from 2000-2009, but only 3 of the 2,255 normal discharges are.

![Discharges per year](open-density-limit-database/outputs/data_by_year.png)



## Prediction Task
- Positive target is defined as `density_limit_phase==1`
- Input: Previous 10 samples for the six signals (~100ms). This was to balance the tradeoff between feeding the models more information but decreasing the number of usable events.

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

A discharge raises an alarm if any of its windows scores above a threshold. In each round, the threshold is set so that about 2% of normal validation discharges raise a false alarm. It is then applied unchanged to the test day. This should put all the models on the same footing, so that number of events caught is a worthwhile comparison.

### 6. Evaluating the models

**1. Events caught -** discharges with an alarm in the 200 ms before the density limit begins, out of 73.

**2. False alarms -** the percentage of normal discharges with at least one alarm.

**3. Warning time -** the median time between the first alarm in that 200 ms and the start of the density limit.

I scored by discharge because one discharge contains multiple windows, so a low false alarm rate per window may still mean many interrupted discharges. What matters in reality is whether a discharge gets a correct warning. 

Alarms more than 200 ms before an event are not counted as either caught or false.

## Results

![Events caught when splitting by discharge and by day](open-density-limit-database/outputs/shot_vs_day.png)

Note: I only ran each model with one random seed, so small differences between models might not mean much.

Events caught out of 73:

| Model | Split by discharge | Split by day | Median warning (split by day) | False alarm rate (split by day) |
|---|---|---|---|---|
| Greenwald limit | 3 | 2 | 55 ms | 2.2% |
| Logistic regression | 8 | 12 | 45 ms | 3.4% |
| Boosted trees | 65 | 41 | 140 ms | 2.5% |
| CNN | 61 | 22 | 135 ms | 3.3% |
| TCN | 62 | 21 | 190 ms | 3.1% |
| GRU | 54 | 21 | 60 ms | 1.9% |

The false alarm rates did not stay at exactly 2% on unseen days, ranging from 1.9% to 3.4%, so the number of events caught is not a perfectly even comparison.

Clearly, splitting by day makes a big difference, because when days are shared, the boosted trees and networks catch many more events. This suggests that models partly recognise the day, although the two splits do also train on different sets of events. The neural networks do not beat the boosted trees. A problem may be that each round only trains on events from five days, which may not be enough for the networks to learn from. The Greenwald limit catches the fewest number of events at this false alarm rate, meaning it separates these events poorly from normal discharges.

### Are the alarms well timed?

The percentages are shares of windows in density limit discharges, split by day. All the models raise alarms more often close to the limit than earlier on. The Greenwald limit and logistic regression have no early alarms, but they also rarely raise an alarm at all.

| Model | Alarm on, last 200 ms | Alarm on, earlier | Events with an early alarm (of 34) |
|---|---|---|---|
| Greenwald limit | 1% | 0% | 0 |
| Logistic regression | 6% | 0% | 0 |
| Boosted trees | 47% | 5% | 8 |
| CNN | 23% | 4% | 5 |
| TCN | 31% | 5% | 8 |
| GRU | 20% | 2% | 3 |

![Alarm timing](open-density-limit-database/outputs/alarm_timing.png)

The boosted trees' alarm is on for 47% of windows in the last 200 ms before the density limit, compared with 5% of earlier windows in the same group of discharges. This suggests they respond to the limit approaching, not just to the type of discharge. However, of the 34 events with data from more than 200 ms before the limit, 8 also set off an alarm that early.

## What signals do the trees need?

To see which signals matter, I hid one signal at a time, trained the trees again without it, and counted how many events they still caught. I also ran a control with all six signals. I repeated this with five random groupings of the days, because the result depends on which days are used for training and testing.

![Events caught after hiding each signal](open-density-limit-database/outputs/signals_removed.png)

A dot is one randomised set of days, while the bar is the average of the five. The dashed line is the average with the six signals.

With all six signals, the trees caught 40 events on average (ranging from 38-43 events). Plasma current and density matter most; without them, the average fell to 21-24 events. This makes sense, because they both appear in the Greenwald limit. Furthermore, the toroidal field matters; without it, the average falls to 32. While the field does affect $q$, it is also a machine setting that differs between event days, so this could be due to the physics or recognition of the day. The data cannot help me determine which is true. Lastly, elongation, minor radius, and triangularity added very little. Removing them changes the average less than the spread between the splits.

## Why do results vary between days?

![Events caught by the boosted trees on each unseen day](open-density-limit-database/outputs/caught_by_day.png)

The trees caught 0/10 events on 6 August 2009. Three of the events have too little history (<100 ms) to be caught by any model, so a fairer comparison would be 0/7. The rest of the events began at a low Greenwald fraction (the lowest median of the eight days), so did not look dangerous. 

![Greenwald fraction and change in current on each event day](open-density-limit-database/outputs/event_days.png)

To test whether the days that the trees had trained on mattered, I repeated the test over five day splits:
| Was 20 August 2009, the only other 2009 event day, in the training set? | Splits | Events caught on 6 August 2009 |
|---|---|---|
| No (used for validation) | 3 | 0, 0, 0 |
| Yes | 2 | 5, 4 |
 
This is only five splits, but it suggests that the trees need to have seen similar discharges and do not generalise well to new conditions.

On the June 2000 and 2001 days, where the trees performed at their best, the current was already falling before the density limit began. The trees may not have predicted the event, but simply noticed that the current was already changing. I hid the change in current and retrained them. They still caught 39 discharges on average, so were not only relying on the change in currrent. The range was wide (25-47), so this was not conclusive.

## Why does the Greenwald limit perform so badly?

The Greenwald limit caught only 2 of the 73 events. The main reason is that the density limit and normal discharges overlap. Events begin at a median Greenwald fraction of only 0.43 (far below 1), and 30% of normal discharges will go above 0.43 at some point without reaching the density limit. To keep false alarms near 2%, the alarm had to be set at about 0.66,  and only 4 of the 73 events began above that. A lower alarm level would have caught more events, but it would also have stopped many normal discharges.

![Greenwald fraction in normal and density limit discharges](open-density-limit-database/outputs/greenwald_overlap.png)

The Greenwald limit only uses density, plasma current and minor radius. The density limit is also thought to depend on how the plasma edge cools, which is affected by heating power and impurities. Two discharges with the same Greenwald fraction could therefore behave differently. I could not test this, because the dataset does not include heating power, impurities or edge temperature.

The Greenwald limit is still a useful guide to the operating range of a tokamak. It was not designed to warn that a density limit is about to begin, and these results suggest that it is a poor alarm on its own for this dataset.

## Limitations

#### Different years
All the events are from 2000-2009, but all except 3 of the normal discharges are from 2014-2016. Splitting by day does not fix this. The false alarm rates also mostly describe 2014-2016 discharges. Testing this properly would need more normal discharges from 2000-2009.

#### Very few event days
There are only 8 event days, and results vary a lot between them. The boosted trees caught 7 of 7 events on one day and 0 of 10 on another (6 August 2009). None of the other models caught any events on that day either, so it may differ from the others.

#### Short histories
7/73 events start too early to have 100 ms of history, so they count as missed. The most any model could catch is 66.

## Conclusion

On this dataset, the models could only partly predict density limits, and none are reliable enough to act as a warning system. Boosted trees did best, while the neural networks had weak predictive power on unseen days, probably because they had too few event days to learn from. How the data was split mattered as much as the choice of model, so more varied data is likely to help more than larger networks.

## Next Steps

I do not think that better architectures alone would beat the trees. They could potentially close the gap, but the only events they have to learn from are from 8 days, so a bigger network would mostly have more room to memorise those days. If anything, I think the networks should be smaller, since the TCN was originally designed for 500 ms of history and now only sees 100 ms. The comparison is also not completely fair yet, because the trees are given how much each signal changed, while the networks have to work that out from the raw signals. Next, I would like to give the networks the same inputs as the trees, add the Greenwald fraction, and average over several random seeds.  More event days, and normal discharges from the same years, would probably help the most, but that would require a different dataset.

## Citations
[1] M. Greenwald, "Density limits in toroidal plasmas," *Plasma Phys. Control. Fusion* **44**, R27 (2002).