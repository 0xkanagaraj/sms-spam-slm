import numpy as np
import pytest

from spam_slm.metrics import brier_score, classification_metrics, expected_calibration_error


def test_classification_metrics_known_values():
    y_true = [1, 1, 1, 0, 0, 0, 0, 0]
    y_pred = [1, 1, 0, 1, 0, 0, 0, 0]
    result = classification_metrics(y_true, y_pred)
    assert result["precision"] == pytest.approx(2 / 3)
    assert result["recall"] == pytest.approx(2 / 3)
    assert result["specificity"] == pytest.approx(4 / 5)
    assert result["f1"] == pytest.approx(2 / 3)


def test_brier_score():
    assert brier_score([1, 0], [1.0, 0.0]) == 0.0
    assert brier_score([1, 0], [0.0, 1.0]) == 1.0


def test_ece_is_zero_for_perfect_confident_predictions():
    assert expected_calibration_error([1, 0, 1, 0], [1.0, 0.0, 1.0, 0.0]) == 0.0


def test_ece_penalizes_overconfidence():
    y_true = np.array([1, 0] * 50)
    probs = np.array([0.99, 0.99] * 50)
    assert expected_calibration_error(y_true, probs) > 0.4
