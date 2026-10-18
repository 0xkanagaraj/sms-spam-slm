import numpy as np


def classification_metrics(y_true, y_pred) -> dict[str, float]:
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    tp = int(((y_true == 1) & (y_pred == 1)).sum())
    tn = int(((y_true == 0) & (y_pred == 0)).sum())
    fp = int(((y_true == 0) & (y_pred == 1)).sum())
    fn = int(((y_true == 1) & (y_pred == 0)).sum())

    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    specificity = tn / (tn + fp) if tn + fp else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {"precision": precision, "recall": recall, "specificity": specificity, "f1": f1}


def brier_score(y_true, spam_probs) -> float:
    return float(np.mean((np.asarray(spam_probs) - np.asarray(y_true)) ** 2))


def expected_calibration_error(y_true, spam_probs, n_bins: int = 10) -> float:
    y_true, spam_probs = np.asarray(y_true), np.asarray(spam_probs)
    predictions = (spam_probs >= 0.5).astype(int)
    confidence = np.maximum(spam_probs, 1 - spam_probs)
    correct = (predictions == y_true).astype(float)

    edges = np.linspace(0.5, 1.0, n_bins + 1)
    bin_ids = np.clip(np.digitize(confidence, edges[1:-1]), 0, n_bins - 1)

    ece = 0.0
    for b in range(n_bins):
        in_bin = bin_ids == b
        if in_bin.any():
            ece += in_bin.mean() * abs(correct[in_bin].mean() - confidence[in_bin].mean())
    return float(ece)
