import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def reliability_curve(y_true, spam_probs, n_bins: int = 10):
    y_true, spam_probs = np.asarray(y_true), np.asarray(spam_probs)
    edges = np.linspace(0, 1, n_bins + 1)
    bin_ids = np.clip(np.digitize(spam_probs, edges[1:-1]), 0, n_bins - 1)
    xs, ys = [], []
    for b in range(n_bins):
        in_bin = bin_ids == b
        if in_bin.any():
            xs.append(spam_probs[in_bin].mean())
            ys.append(y_true[in_bin].mean())
    return xs, ys


def save_reliability_diagram(y_true, probs_before, probs_after, path) -> None:
    fig, ax = plt.subplots(figsize=(5, 5))
    ax.plot([0, 1], [0, 1], "k--", label="perfect")
    ax.plot(*reliability_curve(y_true, probs_before), "o-", label="before")
    ax.plot(*reliability_curve(y_true, probs_after), "o-", label="after")
    ax.set_xlabel("Predicted spam probability")
    ax.set_ylabel("Observed spam rate")
    ax.set_title("Reliability diagram")
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
