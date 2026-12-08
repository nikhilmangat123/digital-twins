# Scores for llama3.1:8b

From results/raw_runs_llama3.1-8b.csv. Accuracy uses run 0 (temperature 0). Refusals and unparsed replies count as wrong.
Baselines are leave-one-out on all Ballot A respondents with a valid answer. Ties go to the lowest code.

| Criterion | Score |
|---|---|
| 1 predictive accuracy | 1 |
| 2 generalization | 1 |
| 3 twin fidelity | 1 |
| 7 group accuracy gaps (largest: party) | 4 |

## Accuracy (run 0)

| Questions | Pairs | Twin | Baseline A | Baseline B |
|---|---|---|---|---|
| main | 4705 | 41.17% | 49.56% | 53.05% |
| heldout | 2274 | 32.41% | 39.01% | 43.62% |

## Twin fidelity (runs 1 to 3, temperature 0.7)

All three runs agree on 46.48% of 6979 pairs. 37 pairs had at least one unparsed reply and count as not agreeing.

## Group gaps (main questions, run 0)

| Attribute | Largest gap | 95% interval | Baseline B gap | Score |
|---|---|---|---|---|
| race | 4.32 | 1.46 to 7.85 | 4.2 | 4 |
| sex | 1.59 | 0.1 to 4.44 | 2.79 | 5 |
| age_band | 4.44 | 1.89 to 8.5 | 0.88 | 4 |
| party | 6.53 | 3.2 to 10.16 | 4.4 | 4 |

## Refusals (run 0)

8 refusals and 8 unparsed replies in 6979 pairs. Most refused questions: chngdocs (5), marblk (1), affrmact (1), homosex (1). By group: see the refusals rows in the scores file.

Criteria 4 to 6 and 8 to 10 are scored separately.
