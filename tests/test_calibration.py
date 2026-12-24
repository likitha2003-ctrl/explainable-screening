import numpy as np
import pytest
from sklearn.calibration import calibration_curve

from explainable_screening.calibration import calibration_table, expected_calibration_error


def test_matches_scikit_learn():
    rng = np.random.default_rng(0)
    p = rng.random(1000)
    y = (rng.random(1000) < p).astype(int)
    observed, predicted = calibration_curve(y, p, n_bins=10, strategy="quantile")
    table = calibration_table(y, p, bins=10)
    assert table["predicted"].to_numpy() == pytest.approx(predicted, abs=1e-9)
    assert table["observed"].to_numpy() == pytest.approx(observed, abs=1e-9)


def test_error_is_zero_when_perfect_and_large_when_wrong():
    y = np.array([0] * 50 + [1] * 50)
    assert expected_calibration_error(calibration_table(y, y.astype(float), 2)) == 0
    assert expected_calibration_error(calibration_table(y, 1.0 - y, 2)) == 1


def test_length_mismatch():
    with pytest.raises(ValueError):
        calibration_table(np.zeros(3), np.zeros(4))
