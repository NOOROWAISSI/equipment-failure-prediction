# Noor's report section — draft for integration

## Dataset and experimental design

The project uses the UCI APS Failure at Scania Trucks dataset (https://archive.ics.uci.edu/dataset/421/aps%2Bfailure%2Bat%2Bscania%2Btrucks). The target distinguishes failures related to the air pressure system (positive) from failures related to other components (negative); negative does not mean that the truck is healthy. The development dataset contains 60,000 records and 170 input variables, including 1,000 positive cases. A stratified 80/20 split with random seed 42 gives 48,000 training records (800 positive) and 12,000 validation records (200 positive). The separate official test dataset is reserved for final evaluation. Accuracy alone is misleading because predicting every validation record as negative would already achieve 98.33% accuracy.

## Preprocessing and leakage prevention

The preprocessing pipeline removes columns with more than 50% missing values, fills remaining missing values using training medians, and removes constant features. For scaled experiments it then standardizes each retained feature using training means and standard deviations. PCA experiments additionally retain components explaining at least 95% of training variance. PCA is dimensionality reduction, not selection of individual original sensors. Each model pipeline is fitted on training data only; during five-fold stratified cross-validation, preprocessing and PCA are fitted separately inside each training fold. The held-out validation data are transformed using these fitted statistics. The raw experiments still include missing-value handling and constant-feature removal, but not standardization.

## Model implementation

K-nearest neighbors (KNN) predicts a class using uniform voting among the K closest training records. The NumPy implementation computes squared Euclidean distances in batches, sorts distances, selects the nearest neighbors, and calculates class vote fractions. It does not call a library KNN classifier. Using identical fitted preprocessing and K=5, its predictions matched the library implementation on all 12,000 full validation records. This confirms agreement on the tested inputs, not equivalence for every possible dataset or tie case.

Logistic regression uses a linear decision score with regularization. The RBF support vector machine (SVM) uses a nonlinear decision boundary; C controls the penalty for training errors. The experiment runner compares unscaled, scaled and scaled-PCA pipelines, then tunes K or C using mean cross-validation F1. The selected values were K=1 for KNN, C=1 for logistic regression and C=10 for SVM. Other hyperparameters were held fixed.

## Controlled experiments and interpretation

| Model | Raw F1 | Scaled F1 | PCA F1 | Tuned F1 |
|---|---:|---:|---:|---:|
| KNN | .532 | .637 | .655 | .708 |
| Logistic regression | .652 | .693 | .642 | .693 |
| SVM | .058 | .476 | .502 | .582 |

Standardization improved default-threshold F1 for all three models. This is especially important for distance-based KNN and RBF SVM, where large numerical feature ranges can dominate distances. Logistic regression without scaling reached the iteration limit of 2,000 without convergence, which limits interpretation of that comparison. PCA improved KNN and SVM F1 compared with scaling alone, but reduced logistic regression F1. KNN tuned had the highest default-threshold F1 among these configurations, while scaled logistic regression had the highest ROC-AUC (.983).

The training/CV F1 gap for KNN at K=1 was approximately .342 (1.000 versus .658), indicating overfitting even though it achieved the highest CV F1 of the tested K values. At K=35 both scores decreased (.491 versus .462), consistent with underfitting. Logistic regression at C=1 showed a smaller gap (.772 versus .716). SVM at C=.1 achieved zero positive-class F1 on training and CV folds; at C=10 the gap was large (.976 versus .465). These observations describe F1 at default thresholds, not all possible operating points.

## Decision support and error cost

The dataset defines a false positive cost of 10 and a false negative cost of 500. The validation threshold search minimizes 10 FP + 500 FN by considering distinct decision scores, keeping ties together. This is appropriate for investigating the trade-off between unnecessary inspections and missed APS failures.

| Configuration | Threshold setting | TN | FP | FN | TP | Recall | Cost |
|---|---|---:|---:|---:|---:|---:|---:|
| SVM scaled | Default (0) | 11792 | 8 | 135 | 65 | .325 | 67580 |
| SVM scaled | Selected (-.952699) | 11504 | 296 | 8 | 192 | .960 | 6960 |

The selected threshold reduces observed validation cost by 89.7%, while increasing false alarms. This makes scaled SVM a candidate for the final decision-support model, not a confirmed winner. Logistic and SVM decision scores are not calibrated probabilities. The thresholds were selected and assessed on the same validation set, so the resulting costs may be optimistic. The final team comparison must use consistent development data and freeze the selected fitted model and threshold before evaluating the official test set.

## Reproducibility and limitations

Run from the repository root with the pinned requirements and original dataset in data/raw:

    python -m pytest tests/ -v
    python -m experiments.noor.run_experiments --quick
    python -m experiments.noor.run_experiments

All 16 tests and 12 full experiments completed locally on December 3, 2026. The first full run was interrupted; the subsequent run completed, with SVM tuning taking approximately 401 seconds. The full experiment logs, confusion counts, CV tables, complexity plots and threshold comparisons are generated in results/noor/full. The files named learning_curve are parameter-complexity plots rather than training-size learning curves. See noor_experiment_summary.md for the detailed results. The original generated artifacts are committed under `results/noor/full` and `results/noor/quick`. No official test performance or robustness results are claimed here.

## Contribution and integration notes

Noor's assigned work covers the shared loading and preprocessing foundation, exploratory analysis, KNN from scratch, KNN/logistic regression/SVM pipelines, scaling and PCA comparisons, tuning, threshold analysis and associated tests. This draft is not the combined final report: baseline and other models, robustness experiments, application integration and final test results belong in the team report after verification. AI assistance was used in code and documentation development and should be disclosed accurately in the submission; the student should verify and be able to explain the implementation and results.


**Note:** This is a historical development report. See [the final report](../final_report.md) for the final comparison and evaluation.
