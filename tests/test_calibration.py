import numpy as np

from spam_slm.calibration import fit_temperature, spam_probability
from spam_slm.metrics import expected_calibration_error


def overconfident_logits(n: int = 4000, scale: float = 4.0):
    rng = np.random.default_rng(0)
    margin = rng.normal(0, 1.5, n)
    labels = (rng.random(n) < 1 / (1 + np.exp(-margin))).astype(int)
    logits = np.stack([-margin * scale / 2, margin * scale / 2], axis=1)
    return logits, labels


def test_temperature_above_one_for_overconfident_model():
    logits, labels = overconfident_logits()
    assert fit_temperature(logits, labels) > 1.5


def test_calibration_reduces_ece():
    logits, labels = overconfident_logits()
    temperature = fit_temperature(logits, labels)
    before = expected_calibration_error(labels, spam_probability(logits))
    after = expected_calibration_error(labels, spam_probability(logits, temperature))
    assert after < before
