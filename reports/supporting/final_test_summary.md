# Final held-out evaluation

The balanced Random Forest configuration was selected using the documented development results before the December 4 final evaluation: 100 trees, class_weight=balanced, random_state=42, threshold=0.09. It was fitted on the fixed 48,000-record training partition, without refitting on validation or test. The validation reproduction check passed. The following numbers are recorded in `results/final_test.json` from Noor's December 4, 2026 run. Jana subsequently reported an earlier exploratory evaluation on the official test set by a previous assistant. Its timing, configurations, results and influence on development have not been independently established. Consequently, the official test set cannot be described as untouched throughout the project, and these metrics cannot be guaranteed to be a fully independent estimate. No further tuning on the official test set is permitted.

| Metric | Validation (12,000) | Official test (16,000) | Test majority baseline |
|---|---:|---:|---:|
| Accuracy | 0.96533 | 0.96813 | 0.97656 |
| Precision | 0.32178 | 0.42197 | 0 |
| Recall | 0.97500 | 0.97333 | 0 |
| F1 | 0.48387 | 0.58871 | 0 |
| ROC-AUC | 0.99287 | 0.99306 | 0.5 |
| TN | 11389 | 15125 | 15625 |
| FP | 411 | 500 | 0 |
| FN | 5 | 10 | 375 |
| TP | 195 | 365 | 0 |
| Cost | 6610 | 10000 | 187500 |

The final model detected 365 of 375 APS failures. Its cost is 10(500) + 500(10) = 10000, a 94.67% reduction compared with the test majority baseline. The baseline has higher accuracy but misses every positive case. Recall remains similar between validation and test, although the class prevalence differs. The model produces 500 false alarms, so inspection workload remains a limitation. Random Forest vote fractions should not be interpreted as calibrated probabilities. Selection was based on the compared configurations, not an exhaustive search, and the official test results must not be used for further tuning.

The local combined suite passed 20 tests before final evaluation. After integration, all 26 tests passed locally on December 4, 2026 in 8.34 seconds. The Streamlit example prediction ran without a visible error; the copied browser text did not expose the table contents. The robustness results are recorded in `results/jana_final_robustness.csv`. The fitted artifact is generated locally by the evaluation script and is not intended for Git tracking.
