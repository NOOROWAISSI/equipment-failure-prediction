# Noor — Experiment Summary

## Setup

APS Failure at Scania Trucks. Full experiments used 48,000 training and 12,000 validation records with a stratified split and seed 42. The quick run used 6,000 training and 2,000 validation records. The official test set was not used. The results below correspond to the generated CSVs and plots from the December 3, 2026 local runs, committed under `results/noor/full` and `results/noor/quick`.

All 16 unit tests passed locally. Scratch KNN and library KNN predictions agreed on all validation inputs in both runs. Twelve full experiments completed after an earlier interrupted attempt.

## Full validation results at default thresholds

| Experiment | Accuracy | Precision | Recall | F1 | ROC-AUC | Cost |
|---|---:|---:|---:|---:|---:|---:|
| KNN scaled | .98975 | .77698 | .540 | .63717 | .92650 | 46310 |
| KNN raw | .98708 | .67176 | .440 | .53172 | .90300 | 56430 |
| KNN PCA | .99025 | .79856 | .555 | .65487 | .93621 | 44780 |
| Logistic scaled | .99033 | .73596 | .655 | .69312 | .98268 | 34970 |
| Logistic raw | .98925 | .70760 | .605 | .65229 | .90337 | 40000 |
| Logistic PCA | .98942 | .73548 | .570 | .64225 | .96920 | 43410 |
| SVM scaled | .98808 | .89041 | .325 | .47619 | .97016 | 67580 |
| SVM raw | .98375 | .85714 | .030 | .05797 | .91810 | 97010 |
| SVM PCA | .98842 | .88608 | .350 | .50179 | .96252 | 65090 |
| KNN tuned | .99058 | .73262 | .685 | .70801 | .84038 | 32000 |
| Logistic tuned | .99033 | .73596 | .655 | .69312 | .98268 | 34970 |
| SVM tuned | .98958 | .87879 | .435 | .58194 | .97521 | 56620 |

Raw here means imputed and filtered but not standardized. Scaling improved default F1 for each model. PCA improved default F1 for KNN and SVM relative to scaling alone, but reduced it for logistic regression. Logistic raw reached the 2,000-iteration limit without convergence; this result is retained with that warning.

## Cost-based decision thresholds

Cost = 10 FP + 500 FN. Thresholds below were selected and evaluated on the same validation set; they are development results, not independent estimates. Logistic and SVM thresholds are decision scores, not probabilities.

| Experiment | Selected threshold | Recall | F1 | Selected cost |
|---|---:|---:|---:|---:|
| KNN scaled | .2 | .860 | .63352 | 15710 |
| KNN raw | .2 | .820 | .51491 | 20730 |
| KNN PCA | .2 | .880 | .63423 | 13790 |
| Logistic scaled | -4.409125138771915 | .950 | .45728 | 9410 |
| Logistic raw | -2.989344094209992 | .785 | .42955 | 25240 |
| Logistic PCA | -4.176029567090909 | .940 | .47959 | 9960 |
| SVM scaled | -.9526987152692376 | .960 | .55814 | 6960 |
| SVM raw | -.9997632590913809 | .835 | .59115 | 18480 |
| SVM PCA | -.9987961118643568 | .950 | .53296 | 8230 |
| KNN tuned | 1.0 | .685 | .70801 | 32000 |
| Logistic tuned | -4.409125138771915 | .950 | .45728 | 9410 |
| SVM tuned | -.9241052806963744 | .955 | .53803 | 7690 |

Scaled SVM has the lowest observed validation cost among these configurations. It detects 192 of 200 positive cases, with 8 false negatives and 296 false positives. Its cost falls from 67,580 to 6,960. KNN tuned has the highest default F1; logistic scaled has the highest ROC-AUC. Final selection requires comparison with Jana's models and the baseline.

## Five-fold cross-validation (F1)

| Model | Parameter | Train | CV |
|---|---|---:|---:|
| KNN | K=1 | 1.00000 | .65754 |
| KNN | K=5 | .71598 | .61735 |
| KNN | K=15 | .61103 | .56065 |
| KNN | K=35 | .49061 | .46219 |
| Logistic | C=.01 | .72390 | .68761 |
| Logistic | C=.1 | .75560 | .71189 |
| Logistic | C=1 | .77162 | .71560 |
| Logistic | C=10 | .77159 | .71464 |
| SVM | C=.1 | .00000 | .00000 |
| SVM | C=1 | .92265 | .37729 |
| SVM | C=10 | .97619 | .46530 |

KNN at K=1 has a large generalization gap despite the highest CV F1. At K=35 both scores are lower, consistent with underfitting. Logistic regression has a relatively modest gap. SVM at C=.1 fails on positive-class F1; higher C gives a large train/CV gap. These conclusions concern default-threshold F1 and may change under cost-based thresholds.

## Remaining work

Compare all team models on the same validation split, select the model and freeze its threshold before final test evaluation, integrate the application, and combine the technical report. AI assistance in coding and documentation must be disclosed in the submission; both students must independently understand and reproduce their work.


**Note:** This is a historical development report. See [the final report](../final_report.md) for the final comparison and evaluation.
