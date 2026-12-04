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

![Training and validation recall](../figures/jana_recall.png)

## Decision thresholds

For each model, the threshold was selected using five-fold out-of-fold training
predictions to minimize 10 × FP + 500 × FN. The selected thresholds were then
evaluated on the separate validation partition.

| Model | Threshold | Default cost | Tuned cost | FP | FN | Recall |
|---|---:|---:|---:|---:|---:|---:|
| Random Forest (balanced) | 0.09 | 22,020 | 6,610 | 411 | 5 | 97.5% |
| Gaussian Naive Bayes | 1.4516e-45 | 15,290 | 10,030 | 553 | 9 | 95.5% |
| Decision Tree | 1 | 30,210 | 30,210 | 71 | 59 | 70.5% |

![Validation cost before and after tuning](../figures/jana_cost.png)

GaussianNB had the lowest default validation cost. After tuning, the balanced
forest at a threshold of 0.09 detected 195 of 200 failures. Compared with its
default decision, it caught 38 additional failures and raised 359 additional
false alarms, saving 15,410 cost units. It was selected as the final shared model.


## Final model selection

The balanced Random Forest was selected after comparing
the six models and the majority baseline.

Its validation cost was 6,610, compared with 7,420
for Noor's best scaled SVM configuration.

The shared model is defined in `src/models/final_model.py`.

- Number of trees: 100
- Class weight: balanced
- Random state: 42
- Decision threshold: 0.09
- Training records: 48,000
- Validation records: 12,000

## Final validation performance

| Metric | Result |
|---|---:|
| Accuracy | 96.53% |
| Precision | 32.18% |
| Recall | 97.50% |
| F1-score | 48.39% |
| ROC-AUC | 0.9929 |
| True negatives | 11,389 |
| False positives | 411 |
| False negatives | 5 |
| True positives | 195 |
| Total cost | 6,610 |

![Confusion matrix](../figures/jana_final_confusion_matrix.png)

## Robustness testing

The final model was fitted once using the training
partition. All perturbation experiments were performed
on the validation partition without retraining or
changing the threshold.

The random seed was fixed at 42. Additional missingness
was simulated by masking feature values. Gaussian noise
and distribution shifts were scaled using feature
standard deviations calculated from training data.

| Experiment | Level | Recall | FP | FN | Cost |
|---|---:|---:|---:|---:|---:|
| Clean Validation | 0% | 97.50% | 411 | 5 | 6,610 |
| Missing Values | 5% | 97.00% | 420 | 6 | 7,200 |
| Missing Values | 10% | 97.00% | 429 | 6 | 7,290 |
| Missing Values | 20% | 96.00% | 411 | 8 | 8,110 |
| Gaussian Noise | 5% | 97.50% | 1,644 | 5 | 18,940 |
| Gaussian Noise | 10% | 96.50% | 2,400 | 7 | 27,500 |
| Gaussian Noise | 20% | 96.50% | 4,324 | 7 | 46,740 |
| Distribution Shift | 10% | 99.00% | 992 | 2 | 10,920 |
| Distribution Shift | 20% | 100.00% | 5,689 | 0 | 56,890 |
| Distribution Shift | 30% | 100.00% | 11,391 | 0 | 113,910 |

![Robustness cost](../figures/jana_final_robustness_cost.png)

![Robustness recall](../figures/jana_final_robustness_recall.png)

The model was relatively robust to additional missing
values. At a masking rate of 20%, recall remained at 96%
and the cost increased to 8,110.

Gaussian noise increased false positives considerably.
At a noise level of 0.20 training standard deviations,
the total cost reached 46,740.

Distribution shift was the most challenging condition.
At a shift of 0.30 training standard deviations, recall
reached 100%, but 11,391 false positives were generated.

These artificial stress tests show that high recall
alone does not guarantee useful or economical predictions.
They do not represent measured real-world sensor failure
rates.

Earlier GaussianNB robustness experiments are retained
as historical results in the results directory.

## Error analysis

The model detected 195 of 200 APS failures and missed
five failures on the original validation partition.

The five false negatives had model scores between
0.00 and 0.06, below the selected threshold of 0.09.

False positives had an average of 29.72 missing features,
compared with 13.69 for correctly classified records.
This indicates an association but does not establish
that missingness directly caused the errors.

False positives contributed 4,110 cost units.
False negatives contributed 2,500 cost units.

![Error cost](../figures/jana_final_error_cost.png)

Detailed error records and summaries are available in
`results/jana_final_errors.csv` and
`results/jana_final_error_summary.csv`.

## Streamlit application

The decision support interface now uses the shared
balanced Random Forest instead of GaussianNB.

The interface accepts an example truck or uploaded CSV
readings and displays predictions, model scores and
missing reading counts.

A failure alert is generated when the positive-class
score is greater than or equal to 0.09.

The interface uses the shared decision function rather
than default classifier predictions.

Model scores are not calibrated guarantees of failure
probability and should support technical inspection
rather than replace it.

## Automated testing

All 24 automated project tests passed in the local run.

- Noor model tests: 5 passed
- Shared foundation tests: 7 passed
- Streamlit and decision rule tests: 8 passed
- Threshold analysis tests: 4 passed

The interface tests cover scores below, equal to,
and above the selected decision threshold.

## Evaluation scope

All results in this report use the training and
validation partitions. No held-out test data was used
to produce the updated robustness and error analysis.

Held-out evaluation and final report consolidation
are handled separately by Noor.
