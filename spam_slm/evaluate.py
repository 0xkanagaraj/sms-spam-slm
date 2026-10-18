import json

import pandas as pd

from spam_slm.calibration import fit_temperature, spam_probability
from spam_slm.config import ARTIFACTS_DIR, DATA_DIR
from spam_slm.inference import load_model, predict_logits
from spam_slm.metrics import brier_score, classification_metrics, expected_calibration_error
from spam_slm.plots import save_reliability_diagram


def score(labels, probs) -> dict[str, float]:
    report = classification_metrics(labels, (probs >= 0.5).astype(int))
    report["brier"] = brier_score(labels, probs)
    report["ece"] = expected_calibration_error(labels, probs)
    return report


def main() -> None:
    tokenizer, model, device = load_model()
    val = pd.read_csv(DATA_DIR / "val.csv")
    test = pd.read_csv(DATA_DIR / "test.csv")

    val_logits = predict_logits(val["text"].tolist(), tokenizer, model, device)
    test_logits = predict_logits(test["text"].tolist(), tokenizer, model, device)

    temperature = fit_temperature(val_logits, val["label"].values)
    before = spam_probability(test_logits)
    after = spam_probability(test_logits, temperature)

    report = {
        "temperature": temperature,
        "test_before_calibration": score(test["label"].values, before),
        "test_after_calibration": score(test["label"].values, after),
    }

    ARTIFACTS_DIR.mkdir(exist_ok=True)
    (ARTIFACTS_DIR / "temperature.json").write_text(json.dumps({"temperature": temperature}))
    (ARTIFACTS_DIR / "report.json").write_text(json.dumps(report, indent=2))
    save_reliability_diagram(test["label"].values, before, after, ARTIFACTS_DIR / "reliability.png")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
