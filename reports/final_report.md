# Equipment Failure Prediction
**An-Najah National University**

Computer Engineering Department

Data Mining and Machine Learning

**Prepared by:**
- Noor Owaissi — 12217844
- Jana Abu Turabi — 12240035

**First Semester 2026/2027**

December 2026

## 1. Engineering problem
In this project, we built a system to predict failures related to the Air Pressure System (APS) in Scania trucks. The positive class represents an APS failure, while the negative class represents a failure in another part of the truck. A negative prediction does not mean that the truck has no problems. Missing an APS failure costs 500 units, while an unnecessary inspection costs 10 units. For this reason, we compared our models mainly using the total error cost (10 FP + 500 FN), not just accuracy. The system helps maintenance technicians decide which trucks need further inspection.

## 2. Dataset and methodology
We used the APS Failure at Scania Trucks dataset from the UCI Machine Learning Repository. It has 60,000 records for development, 170 input features and a separate test file with 16,000 records. Only 1,000 of the development records belong to the positive class, so the dataset is highly imbalanced.

We used a stratified 80/20 split with random state 42. This gave us 48,000 training records with 800 positive cases and 12,000 validation records with 200 positive cases. We also prepared a data dictionary in `data/data_dictionary.csv`.

During preprocessing, we removed columns with more than 50% missing values, replaced the remaining missing values with the median and removed constant features. We kept outliers because unusual readings may be related to actual failures. For the scaling experiments, we used standardization. We also tried PCA with 95% explained variance to reduce the number of dimensions. PCA creates new components instead of selecting individual original features.

We used five-fold stratified cross-validation for tuning. In each fold, the preprocessing steps and PCA were fitted on the training portion only. This prevents the validation portion from affecting the preprocessing statistics. Section 6 explains a limitation concerning earlier use of the official test file.

Dataset: https://archive.ics.uci.edu/dataset/421/aps%2Bfailure%2Bat%2Bscania%2Btrucks

## 3. Model implementation and controlled experiments
We implemented six classifiers: KNN, Logistic Regression, SVM with an RBF kernel, Decision Tree, Random Forest and Gaussian Naive Bayes. We used a majority-class classifier as our baseline.

We also implemented KNN from scratch using NumPy. The implementation calculates squared Euclidean distances in batches, finds the K nearest training samples and predicts the class by voting. To check our implementation, we compared it with scikit-learn using K=5 and the same preprocessed data. Both implementations returned the same predictions for all 12,000 validation records. This does not guarantee identical results for every possible case, especially when distances are tied.

### Scaling and PCA
| Model | Raw F1 | Scaled F1 | PCA F1 | Tuned F1 |
|---|---:|---:|---:|---:|
| KNN | .532 | .637 | .655 | .708 |
| Logistic regression | .652 | .693 | .642 | .693 |
| SVM | .058 | .476 | .502 | .582 |

In the raw experiments, we handled missing values and removed unwanted features but did not apply scaling. From the table, we can see that scaling improved the F1-score of all three models. This was especially noticeable for SVM. KNN and RBF SVM depend on distances, so features with large values can affect their results more than other features. PCA improved KNN and SVM compared with scaling alone, but it reduced the F1-score of Logistic Regression. The unscaled Logistic Regression experiment also reached the maximum number of iterations without convergence.

![Model comparison](../results/noor/full/model_comparison.png)

### Hyperparameter tuning and complexity
For KNN, we tested K=1, 5, 15 and 35. With K=1, the training F1-score was 1.000, but the cross-validation score was .658. The large difference indicates overfitting. With K=35, both scores were low (.491 and .462), which suggests underfitting.

For Logistic Regression, we tested C=.01, .1, 1 and 10. At C=1, the training and cross-validation F1-scores were .772 and .716. For SVM, we tested C=.1, 1 and 10. At C=.1, the F1-score for the positive class was zero in both training and cross-validation. At C=10, the scores were .976 and .465, which shows that the model performed much better on training data.

The Decision Tree without a depth limit had 100% training recall and 70.5% validation recall. A tree with depth 5 had a training-fold recall of 62.9%. For Random Forest, using balanced class weights reduced cross-validation cost. For Gaussian Naive Bayes, a smoothing value of 1e-9 gave the lowest cost among the three tested values.

We used F1-score for some tuning experiments and error cost for others. For the final comparison, we used the same cost function for all models. We only tested a limited number of parameter values.

![KNN complexity](../results/noor/full/knn_learning_curve.png)
![Jana training and validation recall](figures/jana_recall.png)

## 4. Decision threshold and shared comparison
In our first threshold experiment, we selected and evaluated the thresholds using the same validation set. This could make the results look better than they really are. We later changed our approach to select thresholds using cross-validation on the training set.

For each model, we trained on four folds and obtained scores for the fifth fold. We repeated this for all five folds and selected the threshold with the lowest total error cost. After that, we trained the model on all 48,000 training records and evaluated it using the selected threshold on the separate validation set. KNN, Decision Tree, Random Forest and Naive Bayes use positive-class scores, while Logistic Regression and SVM use decision-function scores. These scores should not be treated as guaranteed probabilities. We did not repeat the raw and PCA experiments with the updated threshold selection method.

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

We chose Random Forest because it gave the lowest validation cost among the configurations we compared. Its cost was 22,020 with the default decision rule and decreased to 6,610 after changing the threshold to 0.09. This is a 93.39% reduction compared with the baseline. Our final model uses 100 trees, balanced class weights, random state 42 and a threshold of 0.09. It detected 195 out of 200 APS failures and produced 411 false alarms. The baseline has high accuracy because most records are negative, but it misses every positive case. The full results are available in `results/joint_validation_comparison.csv`.

## 5. Robustness and error analysis
To check how the final model behaves when the input data changes, we performed ten experiments using the validation set. We kept the same trained model and threshold. We introduced missing values, Gaussian noise and distribution shifts. The noise and shifts were based on standard deviations calculated from the training data, and we used random state 42.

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

The results show that the model can handle some additional missing values. However, adding noise or changing the distribution caused many more false positives. At the largest distribution shift, recall reached 100%, but the cost became higher than the clean baseline cost. This shows why recall alone is not enough to evaluate the system. These changes were simulated and do not represent actual measured sensor failure rates.

We also examined the incorrect predictions on the clean validation set. The five false negatives had scores between 0 and 0.06. False positives had an average of 29.72 missing features, compared with 13.69 for correctly classified records. This suggests a relationship between missing values and errors, but it does not prove that missing values caused the errors. The false positives cost 4,110 units and the false negatives cost 2,500 units.

![Robustness cost](figures/jana_final_robustness_cost.png)
![Robustness recall](figures/jana_final_robustness_recall.png)

## 6. Official test evaluation and limitation
On December 4, we ran the final evaluation using the selected Random Forest settings. We first checked that the validation results matched our previous results. The model was trained on the same 48,000 training records, without adding validation or test records to training. The results are saved in `results/final_test.json`.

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

The model detected 365 out of 375 APS failures in the test file. Its total cost was 10,000, compared with 187,500 for the baseline. This is a reduction of 94.67%. The recall was close to the validation recall, but the model still produced 500 false alarms.

**Evaluation limitation:** An earlier AI-assisted experiment used the official test dataset during development, as reported by Jana. We have not verified the exact experiment or whether its results affected earlier decisions. Therefore, we cannot claim that the test set remained completely unused throughout the project. We selected the final model using the recorded validation results and did not use the final test results for further tuning. An additional independent dataset would be needed to confirm the model's performance.

## 7. Application and reproducibility
We developed a simple Streamlit application where the user can use an example truck or upload a CSV file containing truck readings. The application checks the required columns and numeric values before making predictions. It displays the predicted class, model score and number of missing readings. A score greater than or equal to 0.09 produces an APS failure alert. We use the saved Random Forest model, and the scores are not guaranteed failure probabilities.

The repository includes the source code, dependency versions, experiment results, plots and tests. The dataset and trained model file are not uploaded to GitHub because they can be downloaded or generated locally.

Run from the repository root after placing the original CSV files in data/raw:

    python -m pip install -r requirements.txt
    python -m pytest tests/ -v
    python -m experiments.prepare_demo_model
    python -m streamlit run app/app.py

The preparation command trains the final model using only the training partition. It is not necessary to repeat the final test to run the application. After merging our work, we ran all 26 automated tests on December 4, and they passed in 8.34 seconds. We also ran an example prediction through the application without a visible error. During development, one full experiment run was interrupted and later completed successfully. We also recorded the Logistic Regression convergence warning.

## 8. Contributions and conclusion
Noor worked on the project structure, data loading, exploratory analysis, preprocessing, KNN from scratch, KNN, Logistic Regression and SVM experiments, scaling, PCA, threshold tuning, the final comparison and test evaluation.

Jana worked on the data dictionary, baseline, Decision Tree, Random Forest and Naive Bayes experiments, threshold tuning, robustness, error analysis, the Streamlit application and its tests.

We worked together on integration and documentation. We used AI tools to assist with coding, experiment design, result analysis and writing the report. Both team members are responsible for checking the work and understanding the code and results.

From our experiments, Random Forest with a threshold of 0.09 was the best choice for this project based on validation cost. It detected most APS failures in the available data, but false alarms are still a problem, especially when the input distribution changes. The model scores are not calibrated probabilities, and the earlier test exposure limits our evaluation. In future work, we would test the model using a new independent dataset and study how changes in sensor readings affect the number of inspections.
