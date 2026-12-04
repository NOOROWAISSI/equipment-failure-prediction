import json
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

root = Path(__file__).resolve().parents[1]
results = root / "results"
reports = root / "reports"
reports.mkdir(exist_ok=True)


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
    ax.figure.savefig(reports / filename, dpi=180, bbox_inches="tight")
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

![Training and validation recall](jana_recall.png)

## Decision thresholds

For each model, the threshold was selected using five-fold out-of-fold training
predictions to minimize 10 × FP + 500 × FN. The selected thresholds were then
evaluated on the separate validation partition.

{chr(10).join(threshold_table)}

![Validation cost before and after tuning](jana_cost.png)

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

(reports / "jana_validation_report.md").write_text(report, encoding="utf-8")
print("Saved: reports/jana_validation_report.md")
print("Saved: reports/jana_recall.png")
print("Saved: reports/jana_cost.png")