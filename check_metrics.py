"""Recompute the README metrics from its confusion matrix, with no model imports."""
from pathlib import Path


def check():
    report = Path(__file__).with_name("README.md").read_text(encoding="utf-8")
    holdout = report.split("### Holdout results", 1)[1].split("\n## ", 1)[0]
    rows = {}
    for line in holdout.splitlines():
        if line.startswith("|"):
            key, *values = [s.strip() for s in line.strip("|").split("|")]
            rows[key] = values
    tn, fp = map(int, rows["No"])
    fn, tp = map(int, rows["Yes"])
    if (tn, fp, fn, tp) != (254, 1, 36, 3):
        raise ValueError("Review the reference split and update the model report.")
    scores = {
        "Accuracy": (tp + tn) / (tp + tn + fp + fn),
        "Precision for Yes": tp / (tp + fp),
        "Recall for Yes": tp / (tp + fn),
        "F1 for Yes": 2 * tp / (2 * tp + fp + fn),
    }
    for label, score in scores.items():
        expected = f"{score:.2%}"
        if rows[label] != [expected]:
            raise ValueError(f"{label} should be {expected}")
        print(label, expected)


if __name__ == "__main__":
    check()
