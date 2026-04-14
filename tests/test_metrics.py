"""tests/test_metrics.py"""
import pytest
from benchforge.generator import BenchmarkItem
from benchforge.metrics import BenchmarkMetrics


def make_item(item_id, difficulty, domain="ml", labels=None, irt_d=None):
    item = BenchmarkItem(
        item_id=item_id, domain=domain, question="Q?",
        answer="A", distractors=[], difficulty_estimate=difficulty, item_type="mcq"
    )
    item.reviewer_labels = labels or []
    item.irt_difficulty = irt_d
    return item


def test_metrics_mean_difficulty():
    items = [make_item(f"i{i}", d) for i, d in enumerate([0.2, 0.4, 0.6, 0.8])]
    report = BenchmarkMetrics(items).compute()
    assert report.mean_difficulty == pytest.approx(0.5, abs=0.01)


def test_metrics_fleiss_kappa_perfect():
    items = [make_item("i0", 0.5, labels=["correct", "correct", "correct"])]
    report = BenchmarkMetrics(items).compute()
    assert report.fleiss_kappa == pytest.approx(1.0, abs=0.01)


def test_metrics_fleiss_kappa_no_agreement():
    items = [make_item("i0", 0.5, labels=["A", "B", "C", "D"])]
    report = BenchmarkMetrics(items).compute()
    assert report.fleiss_kappa < 0.5


def test_metrics_difficulty_histogram_sums_to_n():
    items = [make_item(f"i{i}", i * 0.1) for i in range(10)]
    report = BenchmarkMetrics(items).compute()
    total = sum(report.difficulty_histogram.values())
    assert total == 10


def test_metrics_low_confidence_count():
    items = [
        make_item("i0", 0.5, labels=["correct", "wrong", "wrong"]),   # conf=0.33
        make_item("i1", 0.5, labels=["correct", "correct", "correct"]),  # conf=1.0
    ]
    report = BenchmarkMetrics(items, confidence_threshold=0.8).compute()
    assert report.n_low_confidence == 1
    assert report.n_high_confidence == 1


def test_metrics_uses_irt_difficulty_over_estimate():
    item = make_item("i0", difficulty=0.2, irt_d=0.9)
    report = BenchmarkMetrics([item]).compute()
    # IRT b=0.9 maps to normalized ~(0.9+4)/8 = 0.6125
    assert report.mean_difficulty > 0.5
