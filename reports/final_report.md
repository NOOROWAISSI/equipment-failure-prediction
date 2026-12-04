# Equipment Failure Prediction
Data Mining and Machine Learning — An-Najah National University
Team: Noor and Jana | December 2026

## 1. Engineering problem
The decision support system flags Scania trucks for inspection of the air pressure system (APS). A positive class denotes an APS-related failure, whereas a negative class denotes a failure in another component, not necessarily a healthy truck. Missing an APS failure costs 500 units and an unnecessary APS inspection costs 10 units. Consequently, the main selection criterion is total error cost, 10 FP + 500 FN, rather than accuracy alone. The intended user is a maintenance technician; the model supports rather than replaces inspection.

## 2. Dataset and methodology
The UCI APS Failure at Scania Trucks dataset contains 60,000 development records, 170 anonymized input features and a separate 16,000-record official test partition. The development set contains 1,000 positive cases. A fixed stratified 80/20 split (seed 42) gives 48,000 training records (800 positive) and 12,000 validation records (200 positive). The data dictionary is in data/data_dictionary.csv. The preprocessing pipeline removes columns with over 50% missingness, fills missing values with training medians and removes constant features. Outliers are retained because extreme readings may carry failure information. Scaled experiments standardize the retained inputs. PCA experiments retain components explaining 95% of training variance. PCA transforms features rather than selecting individual sensors. Preprocessing and PCA are fitted inside each training fold, and validation data are transformed with fitted statistics. Five-fold stratified cross-validation is used for model tuning. The earlier evaluation exposure limitation is explained in Section 6.

Dataset: https://archive.ics.uci.edu/dataset/421/aps%2Bfailure%2Bat%2Bscania%2Btrucks

## 3. Model implementation and controlled experiments
Six classifiers are compared with a majority-class baseline: KNN, logistic regression, RBF SVM, decision tree, balanced random forest and Gaussian Naive Bayes. KNN is additionally implemented with NumPy, computing squared Euclidean distances in batches, selecting the K nearest records and voting. With identical fitted preprocessing and K=5, predictions matched scikit-learn on all 12,000 validation records. This verifies agreement for the tested inputs, not every possible tie case.

### Scaling and PCA
| Model | Raw F1 | Scaled F1 | PCA F1 | Tuned F1 |
|---|---:|---:|---:|---:|
| KNN | .532 | .637 | .655 | .708 |
| Logistic regression | .652 | .693 | .642 | .693 |
| SVM | .058 | .476 | .502 | .582 |

Raw means imputed and filtered but not standardized. Scaling improved default F1 for each model; distance-based KNN and RBF SVM are especially affected by feature ranges. PCA improved KNN and SVM but reduced logistic regression F1 relative to scaling. Unscaled logistic regression reached its iteration limit without convergence; this warning is retained in the experiment log.

![Model comparison](../results/noor/full/model_comparison.png)

### Hyperparameter tuning and complexity
KNN tested K=1,5,15,35; K=1 gave training/CV F1 of 1.000/.658, showing a large generalization gap, while K=35 gave .491/.462, consistent with underfitting. Logistic regression tested C=.01,.1,1,10; C=1 gave .772/.716. SVM tested C=.1,1,10; C=.1 had zero positive F1 on both partitions, while C=10 gave .976/.465, showing overfitting. The unrestricted decision tree reached perfect training recall but only 70.5% validation recall; depth 5 had lower training-fold recall (62.9%). Balanced forest weights improved cross-validation cost compared with unweighted forest, and GaussianNB smoothing 1e-9 gave the lowest cost among its three tested values. These tuning objectives differed between subsets of models (F1 or cost); the shared threshold and validation comparison use cost. The explored settings are not an exhaustive search.

![KNN complexity](../results/noor/full/knn_learning_curve.png)
![Jana training and validation recall](jana_recall.png)

## 4. Decision threshold and shared comparison
The initial Noor threshold experiment selected and evaluated thresholds on the same validation partition, which may overstate performance. The revised comparison uses out-of-fold scores from the training partition: fit on four folds, score the fifth, repeat five times, and choose the score cutoff minimizing total error cost. Then fit the fixed configuration on 48,000 training records and apply the cutoff to the separate validation partition. KNN, tree, forest and Naive Bayes use positive-class scores; logistic regression and SVM use decision functions. Scores are not guaranteed calibrated probabilities. Raw and PCA variants were not repeated under the revised threshold method.

| Configuration | Precision | Recall | F1 | ROC-AUC | Cost |
|---|---:|---:|---:|---:|---:|
| Random Forest balanced | .322 | .975 | .484 | .993 | 6610 |
| SVM scaled | .395 | .955 | .559 | .970 | 7420 |
| SVM tuned | .344 | .955 | .505 | .975 | 8150 |
| Logistic scaled | .301 | .945 | .457 | .983 | 9880 |
| GaussianNB | .257 | .955 | .405 | .970 | 10030 |
| KNN scaled | .501 | .860 | .634 | .926 | 15710 |
| Decision Tree | .665 | .705 | .684 | .849 | 30210 |
| KNN tuned | .733 | .685 | .708 | .840 | 32000 |
| Majority baseline | 0 | 0 | 0 | .500 | 100000 |

The balanced forest has the lowest validation cost among the compared configurations (93.39% below baseline). Its default cost was 22,020; selecting threshold .09 reduces cost to 6,610. The fixed configuration is 100 trees, balanced class weights, seed 42, threshold .09. It detects 195 of 200 positive validation cases, with 411 false alarms. The baseline achieves high accuracy only because positives are rare. All detailed confusion counts and accuracy values are in results/joint_validation_comparison.csv.

## 5. Robustness and error analysis
The fixed forest was evaluated on copies of validation data, without retraining or threshold changes. Missingness was simulated by masking inputs, Gaussian noise and distribution shifts were scaled by training standard deviations, and seed 42 was used.

| Condition | Recall | FP | FN | Cost |
|---|---:|---:|---:|---:|
| Clean | .975 | 411 | 5 | 6610 |
| Missing 5% | .970 | 420 | 6 | 7200 |
| Missing 10% | .970 | 429 | 6 | 7290 |
| Missing 20% | .960 | 411 | 8 | 8110 |
| Noise .05 SD | .975 | 1644 | 5 | 18940 |
| Noise .10 SD | .965 | 2400 | 7 | 27500 |
| Noise .20 SD | .965 | 4324 | 7 | 46740 |
| Shift .10 SD | .990 | 992 | 2 | 10920 |
| Shift .20 SD | 1.000 | 5689 | 0 | 56890 |
| Shift .30 SD | 1.000 | 11391 | 0 | 113910 |

Missingness is relatively well tolerated, but noise and shift sharply increase false alarms. At the largest shift, cost exceeds the clean majority baseline despite perfect recall. The stress tests are artificial, not measured sensor failure rates. Five missed failures had scores between 0 and .06. False positives had an average of 29.72 missing features versus 13.69 for correctly classified records; this is an association, not proof of causation. Clean validation false positives cost 4,110 and false negatives cost 2,500.

![Robustness cost](jana_final_robustness_cost.png)
![Robustness recall](jana_final_robustness_recall.png)

## 6. Official test evaluation and limitation
The final evaluation on December 4 reproduced the fixed validation results before reading the official test partition. The forest was trained on the same 48,000 records, not on validation or test. Results are recorded in results/final_test.json.

| Metric | Validation | Official test | Test majority baseline |
|---|---:|---:|---:|
| Accuracy | .96533 | .96813 | .97656 |
| Precision | .32178 | .42197 | 0 |
| Recall | .97500 | .97333 | 0 |
| F1 | .48387 | .58871 | 0 |
| ROC-AUC | .99287 | .99306 | .50000 |
| TN | 11389 | 15125 | 15625 |
| FP | 411 | 500 | 0 |
| FN | 5 | 10 | 375 |
| TP | 195 | 365 | 0 |
| Cost | 6610 | 10000 | 187500 |

The model detects 365 of 375 APS failures, reducing cost by 94.67% relative to the majority baseline. However, 500 unnecessary alerts remain. Recall is similar on validation and test.

**Prior test exposure:** After this run, Jana reported that an earlier assistant had evaluated the official test dataset during development. Its timing, configurations, results and influence on model decisions have not been independently established. The official test cannot therefore be described as untouched throughout development, and the reported metrics cannot be guaranteed fully independent. The final configuration was selected from the recorded validation comparison; no additional tuning using the official test results is permitted. A genuinely new external evaluation set would be needed for a fully independent confirmation.

## 7. Application and reproducibility
The Streamlit application accepts an example truck or uploaded CSV, validates numeric readings and required columns, and displays predictions, model scores and missing-reading counts. It loads the shared forest artifact and applies the fixed score cutoff .09, including equality. Scores are not calibrated guarantees. The repository contains pinned dependencies, fixed seed, model code, experiment logs, plots and tests. The raw dataset and trained artifact are excluded from Git and must be downloaded or generated locally.

Run from the repository root after placing the original CSV files in data/raw:

    python -m pip install -r requirements.txt
    python -m pytest tests/ -v
    python -m experiments.prepare_demo_model
    python -m streamlit run app/app.py

The preparation command trains the fixed model on the training partition only. The recorded final test should not be rerun for tuning. All 26 automated tests passed locally on December 4 in 8.34 seconds, including the threshold boundary and interface tests. A local example prediction also ran without a visible error. Earlier logs include a convergence warning and interrupted full run followed by successful completion.

## 8. Contributions and conclusion
Noor: shared foundation, loading, exploratory analysis, preprocessing, scratch KNN, KNN/logistic/SVM experiments, scaling/PCA, threshold tuning, shared comparison and official test evaluation. Jana: dictionary, baseline, tree/forest/Naive Bayes experiments, threshold tuning, robustness and error analysis, interface and its tests. Both contributed to integration and documentation. AI assistance was used in implementation, experiment design, analysis and report drafting; both students are responsible for verifying, reproducing, explaining and modifying the submitted work.

The selected forest offers a cost-effective decision rule on the available data, but sensor distribution changes, false alarms, uncalibrated scores and prior test exposure limit the conclusions. Future work should include independent external evaluation and monitoring of input distribution and inspection workload.
