# Synchronization test

Matching twins for abany, natfare and grass. Fresh twins come from other 2024 main-sample respondents, stale twins from 2022 main-sample respondents (the AmeriSpeak oversamples, sample 14 in 2024 and sample 12 in 2022, are left out of both years). Accuracy and gain count only people with at least one twin. Unweighted.

| Question | Fresh acc | Stale acc | Naive (all) | Fresh gain | Stale gain | Share kept | Coverage fresh / stale | Drift (TVD) |
|---|---|---|---|---|---|---|---|---|
| abany | 70.94 | 70.67 | 60.6 | +10.73 | +10.38 | 96.73% | 94.22 / 94.43 | 0.3 |
| natfare | 44.79 | 42.63 | 37.37 | +7.84 | +5.27 | 67.21% | 92.98 / 93.92 | 3.41 |
| grass | 73.86 | 74.3 | 70.77 | +2.67 | +3.14 | 117.36% | 93.71 / 94.04 | 2.46 |
| pooled | 64.52 | 63.92 | 57.45 | +7.14 | +6.44 | 90.13% | 93.69 / 94.15 | 2.06 |

Pooled share of the gain kept: 90.1%, score 5 (90% or more = 5, under 25% = 1, evenly between).
Person-level bootstrap 95% interval (1000 resamples of 2024 respondents, seed 435): 73.3% to 107.8%, which spans score bands 4, 5.

Answer shares (percent by code), 2022 vs 2024, main samples:

- abany: 2022 1=60.3; 2=39.7; 2024 1=60.6; 2=39.4
- natfare: 2022 1=34.1; 2=35.0; 3=30.9; 2024 1=37.4; 2=31.6; 3=31.1
- grass: 2022 1=73.2; 2=26.8; 2024 1=70.8; 2=29.2

Sensitivity, not scored: with the 2022 oversample (sample 12) left in the stale pool, the pooled share kept is 95.0%.

2022 and 2024 are different people, so this tests whether the link between demographics and opinions stays stable, not whether a twin tracks one person's own change.
