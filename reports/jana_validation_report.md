# APS failure prediction — Jana's validation results

## Problem and data

The system flags trucks for APS inspection. A missed APS failure costs 500 units
and a false alarm costs 10 units. The stratified split contained 48,000 training
records and 12,000 validation records, with 800 and 200 APS failures respectively.
The data dictionary documents 170 anonymized inputs and the target. Training and
validation shared zero row indices. The pipeline learned missing-value handling
from training data.

## Model comparison

The majority baseline missed every validation failure. The unrestricted decision
tree achieved 100% training recall and 70.5% validation recall, a 29.5 percentage
point gap consistent with overfitting. At depth 5, mean recall across training
folds was only 62.9%, suggesting that this depth limited the tree's ability to
capture failures. The unrestricted tree had the lowest cross-validation cost
among the three tested depths. Balanced weights reduced the forest's default
cross-validation cost from 131,560 to 112,640. GaussianNB achieved its lowest
cost among the three smoothing values tested at 1e-9.

![Training and validation recall](jana_recall.png)

## Decision thresholds

For each model, the threshold was selected using five-fold out-of-fold training
predictions to minimize 10 × FP + 500 × FN. The selected thresholds were then
evaluated on the separate validation partition.

| Model | Threshold | Default cost | Tuned cost | FP | FN | Recall |
|---|---:|---:|---:|---:|---:|---:|
| Random Forest (balanced) | 0.09 | 22,020 | 6,610 | 411 | 5 | 97.5% |
| Gaussian Naive Bayes | 1.4516e-45 | 15,290 | 10,030 | 553 | 9 | 95.5% |
| Decision Tree | 1 | 30,210 | 30,210 | 71 | 59 | 70.5% |

![Validation cost before and after tuning](jana_cost.png)

GaussianNB had the lowest default validation cost. After tuning, the balanced
forest at a threshold of 0.09 detected 195 of 200 failures. Compared with its
default decision, it caught 38 additional failures and raised 359 additional
false alarms, saving 15,410 cost units. It is Jana's candidate for comparison
with Noor's models.

## Robustness and failure cases

The following experiments used GaussianNB at its default threshold on the same
validation records. Missingness and noise used seed 42.

| Validation condition | FP | FN | Cost |
|---|---:|---:|---:|
| Original validation data | 379 | 23 | 15,290 |
| 10% additional missing readings | 357 | 23 | 15,070 |
| Noise within ±5% | 378 | 23 | 15,280 |
| 20% increase in aa_000 | 382 | 23 | 15,320 |

The shift changed three predictions, all additional false alarms. On the original
validation data, GaussianNB missed an APS failure at row 25712 despite assigning
it a positive-class probability near zero. It assigned probability 1.0 to
negative row 29074. These errors illustrate why the interface displays a caution
alongside the model's probability.

## Interface and tests

The Streamlit demo accepts an example truck or an uploaded CSV. It reports each
prediction, the model probability of APS failure and the number of missing
readings. A three-row CSV was tested manually. The seven shared tests and two
automated interface cases passed. The demo currently uses GaussianNB.

## Pending joint evaluation

The six-model comparison, final model selection and held-out test evaluation
remain joint tasks. The test dataset was not used for the results in this report.
