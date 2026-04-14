"""tests/test_irt.py"""
import numpy as np
import pytest
from benchforge.generator import BenchmarkItem
from benchforge.irt import IRTCalibrator


def make_items(n: int) -> list[BenchmarkItem]:
    return [
        BenchmarkItem(
            item_id=f"item-{i:03d}",
            domain="test",
            question=f"Test question {i}",
            answer="Answer",
            distractors=[],
            difficulty_estimate=float(i) / n,
            item_type="mcq",
        )
        for i in range(n)
    ]


def make_response_matrix(n_respondents: int, n_items: int, seed: int = 42) -> np.ndarray:
    rng = np.random.default_rng(seed)
    # Simulate easier items (lower index) having higher correct rates
    probs = np.linspace(0.8, 0.2, n_items)
    matrix = np.zeros((n_respondents, n_items))
    for j in range(n_items):
        matrix[:, j] = rng.binomial(1, probs[j], n_respondents)
    return matrix


def test_irt_fit_returns_calibrated_items():
    items = make_items(10)
    R = make_response_matrix(50, 10)
    calibrator = IRTCalibrator(n_iter=20)
    calibrated, report = calibrator.fit(items, R)
    assert len(calibrated) == 10
    for item in calibrated:
        assert item.irt_difficulty is not None
        assert item.irt_discrimination is not None


def test_irt_difficulty_ordering():
    """Harder items (fewer correct) should have higher IRT difficulty."""
    items = make_items(5)
    R = make_response_matrix(100, 5)
    calibrator = IRTCalibrator(n_iter=50)
    calibrated, _ = calibrator.fit(items, R)
    # Item 4 has lower correct rate (0.2) than item 0 (0.8)
    # So item 4 should have higher difficulty
    assert calibrated[4].irt_difficulty > calibrated[0].irt_difficulty


def test_irt_discrimination_positive():
    items = make_items(5)
    R = make_response_matrix(100, 5)
    calibrator = IRTCalibrator(n_iter=50)
    calibrated, _ = calibrator.fit(items, R)
    for item in calibrated:
        assert item.irt_discrimination >= 0


def test_irt_report_fields():
    items = make_items(5)
    R = make_response_matrix(30, 5)
    calibrator = IRTCalibrator(n_iter=10)
    _, report = calibrator.fit(items, R)
    assert report.n_items == 5
    assert report.n_respondents == 30
    assert isinstance(report.converged, bool)
    assert isinstance(report.mean_difficulty, float)


def test_icc_probability_range():
    """ICC must always return probabilities in [0, 1]."""
    a = np.array([0.5, 1.0, 2.0])
    b = np.array([-1.0, 0.0, 1.0])
    for theta in [-3.0, 0.0, 3.0]:
        p = IRTCalibrator._icc(a, b, theta)
        assert np.all(p >= 0)
        assert np.all(p <= 1)
