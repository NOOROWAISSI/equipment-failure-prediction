import json
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

root = Path(__file__).resolve().parents[1]
results = root / "results"
reports = root / "reports"
reports.mkdir(exist_ok=True)
figures = reports / "figures"
supporting = reports / "supporting"
figures.mkdir(exist_ok=True)
supporting.mkdir(exist_ok=True)


def save_chart(table, title, ylabel, filename, fmt):
    ax = table.plot.bar(
        figsize=(8, 4.5), rot=0, color=["#286782", "#CB7637"], width=0.7
    )
    for bars in ax.containers:
        ax.bar_label(bars, fmt=fmt, padding=3, fontsize=9)
    ax.set_title(title)
    ax.set_xlabel("")
    ax.set_ylabel(ylabel)
    ax.margins(y=0.22)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.10), ncol=2)
    ax.figure.tight_layout()
    ax.figure.savefig(figures / filename, dpi=180, bbox_inches="tight")
    plt.close(ax.figure)


scores = pd.read_csv(results / "jana_train_validation.csv")
recall = scores.pivot(index="model", columns="split", values="recall")
names = {
    "Majority baseline": "Baseline",
    "Decision Tree": "Decision Tree",
    "Random Forest (balanced)": "Random Forest",
    "Gaussian Naive Bayes": "Naive Bayes",
}
recall = recall.loc[list(names), ["train", "validation"]].rename(index=names)
recall.columns = ["Training", "Validation"]
save_chart(recall * 100, "APS failure recall by model", "Recall (%)",
           "jana_recall.png", "%.1f")

thresholds = pd.read_csv(results / "jana_thresholds.csv").set_index("model")
cost = thresholds[["val_default_cost", "val_tuned_cost"]].rename(index=names)
cost.columns = ["Default decision", "Tuned threshold"]
save_chart(cost, "Validation cost before and after threshold tuning",
           "Cost units", "jana_cost.png", "%.0f")

threshold_table = [
    "| Model | Threshold | Default cost | Tuned cost | FP | FN | Recall |",
    "|---|---:|---:|---:|---:|---:|---:|",
]
for name, r in thresholds.sort_values("val_tuned_cost").iterrows():
    threshold_table.append(
        f"| {name} | {r.threshold:.5g} | {r.val_default_cost:,.0f} | "
        f"{r.val_tuned_cost:,.0f} | {r.val_fp:.0f} | {r.val_fn:.0f} | "
        f"{r.val_recall:.1%} |"
    )


def read_result(filename):
    return json.loads((results / filename).read_text(encoding="utf-8"))


missing = read_result("gaussian_nb_missingness.json")["metrics"]
noise = read_result("gaussian_nb_noise.json")["metrics"]
shift = read_result("gaussian_nb_shift.json")
conditions = {
    "Original validation data": missing["original"],
    "10% additional missing readings": missing["extra_missing_10pct"],
    "Noise within ±5%": noise["noise_5pct"],
    "20% increase in aa_000": shift["shifted"],
}
robustness_table = [
    "| Validation condition | FP | FN | Cost |",
    "|---|---:|---:|---:|",
]
for condition, metrics in conditions.items():
    robustness_table.append(
        f"| {condition} | {metrics['fp']} | {metrics['fn']} | {metrics['cost']:,} |"
    )

report = f"""# APS failure prediction — Jana's validation results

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

{chr(10).join(threshold_table)}

![Validation cost before and after tuning](../figures/jana_cost.png)

GaussianNB had the lowest default validation cost. After tuning, the balanced
forest at a threshold of 0.09 detected 195 of 200 failures. Compared with its
default decision, it caught 38 additional failures and raised 359 additional
false alarms, saving 15,410 cost units. It is Jana's candidate for comparison
with Noor's models.

## Robustness and failure cases

The following experiments used GaussianNB at its default threshold on the same
validation records. Missingness and noise used seed 42.

{chr(10).join(robustness_table)}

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
"""

(supporting / "jana_validation_report.md").write_text(report, encoding="utf-8")
print("Saved: reports/supporting/jana_validation_report.md")
print("Saved: reports/figures/jana_recall.png")
print("Saved: reports/figures/jana_cost.png")


# Final Random Forest validation results

robustness = pd.read_csv(
    results / "jana_final_robustness.csv"
)

errors = pd.read_csv(
    results / "jana_final_errors.csv"
)

error_summary = pd.read_csv(
    results / "jana_final_error_summary.csv"
)

clean = robustness[
    robustness["experiment"] == "Clean Validation"
].iloc[0]


# Robustness charts

for metric, ylabel, filename in [
    ("cost", "Error cost", "jana_final_robustness_cost.png"),
    ("recall", "Recall (%)", "jana_final_robustness_recall.png"),
]:
    fig, ax = plt.subplots(figsize=(9, 5))

    for experiment in [
        "Missing Values",
        "Gaussian Noise",
        "Distribution Shift",
    ]:
        subset = pd.concat([
            robustness[
                robustness["experiment"] == "Clean Validation"
            ],
            robustness[
                robustness["experiment"] == experiment
            ],
        ]).sort_values("level")

        values = subset[metric]

        if metric == "recall":
            values = values * 100

        ax.plot(
            subset["level"],
            values,
            marker="o",
            linewidth=2,
            label=experiment,
        )

    ax.set_title(f"Random Forest robustness: {metric}")
    ax.set_xlabel("Perturbation level (relative)")
    ax.set_ylabel(ylabel)
    ax.legend()
    ax.grid(alpha=0.25)

    fig.tight_layout()
    fig.savefig(figures / filename, dpi=180)
    plt.close(fig)


# Confusion matrix

matrix = [
    [int(clean["tn"]), int(clean["fp"])],
    [int(clean["fn"]), int(clean["tp"])],
]

fig, ax = plt.subplots(figsize=(6, 5))
image = ax.imshow(matrix, cmap="Blues")

for i in range(2):
    for j in range(2):
        value = matrix[i][j]

        ax.text(
            j, i, f"{value:,}",
            ha="center",
            va="center",
            fontsize=15,
            color="white" if value > 6000 else "black",
        )

ax.set_xticks([0, 1], ["Normal", "APS Failure"])
ax.set_yticks([0, 1], ["Normal", "APS Failure"])
ax.set_xlabel("Predicted class")
ax.set_ylabel("Actual class")
ax.set_title("Random Forest validation confusion matrix")

fig.colorbar(image)
fig.tight_layout()
fig.savefig(
    figures / "jana_final_confusion_matrix.png",
    dpi=180
)
plt.close(fig)


# Error cost chart

error_cost = error_summary[
    error_summary["error_type"] != "Correct"
]

fig, ax = plt.subplots(figsize=(6, 4))

bars = ax.bar(
    error_cost["error_type"],
    error_cost["total_cost"],
    color=["#CB7637", "#286782"],
)

ax.bar_label(bars, fmt="%.0f", padding=3)
ax.set_ylabel("Cost units")
ax.set_title("Validation error cost by type")
ax.margins(y=0.15)

fig.tight_layout()
fig.savefig(
    figures / "jana_final_error_cost.png",
    dpi=180
)
plt.close(fig)


# Build robustness results table

final_table = [
    "| Experiment | Level | Recall | FP | FN | Cost |",
    "|---|---:|---:|---:|---:|---:|",
]

for _, row in robustness.iterrows():
    final_table.append(
        f"| {row['experiment']} | {row['level']:.0%} | "
        f"{row['recall']:.2%} | "
        f"{int(row['fp']):,} | "
        f"{int(row['fn']):,} | "
        f"{int(row['cost']):,} |"
    )


# Update the existing report

report_path = supporting / "jana_validation_report.md"

old_report = report_path.read_text(encoding="utf-8")

report = old_report.split(
    "## Robustness and failure cases"
)[0]

report = report.replace(
    "It is Jana's candidate for comparison\nwith Noor's models.",
    "It was selected as the final shared model."
)

report += f"""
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
| Accuracy | {clean['accuracy']:.2%} |
| Precision | {clean['precision']:.2%} |
| Recall | {clean['recall']:.2%} |
| F1-score | {clean['f1']:.2%} |
| ROC-AUC | {clean['roc_auc']:.4f} |
| True negatives | {int(clean['tn']):,} |
| False positives | {int(clean['fp']):,} |
| False negatives | {int(clean['fn']):,} |
| True positives | {int(clean['tp']):,} |
| Total cost | {int(clean['cost']):,} |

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

{chr(10).join(final_table)}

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
"""

report_path.write_text(report, encoding="utf-8")

print("Updated final validation report.")
print("Saved final robustness and error analysis figures.")
