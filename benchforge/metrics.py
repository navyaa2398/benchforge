"""
benchforge/metrics.py

Benchmark quality metrics:
- Fleiss' kappa (multi-rater inter-annotator agreement)
- Difficulty distribution statistics
- Label confidence distributions
- Per-category difficulty histograms
"""

from __future__ import annotations

import math
import logging
from collections import Counter
from dataclasses import dataclass, field
from typing import Optional

logger = logging.getLogger(__name__)


@dataclass
class MetricsReport:
    n_items: int
    fleiss_kappa: float
    mean_difficulty: float
    std_difficulty: float
    median_difficulty: float
    n_low_confidence: int           # items with label confidence below threshold
    n_high_confidence: int
    confidence_threshold: float
    difficulty_histogram: dict[str, int]   # "0.0-0.2": count, etc.
    per_category_difficulty: dict[str, float]

    def summary(self) -> str:
        lines = [
            f"BenchmarkMetrics ({self.n_items} items)",
            f"  Fleiss kappa:          {self.fleiss_kappa:.4f}  {'(good)' if self.fleiss_kappa > 0.6 else '(marginal)'}",
            f"  Difficulty (mean/std): {self.mean_difficulty:.3f} / {self.std_difficulty:.3f}",
            f"  Low-confidence items:  {self.n_low_confidence}",
            f"  Difficulty distribution:",
        ]
        for bucket, count in sorted(self.difficulty_histogram.items()):
            bar = "#" * (count * 20 // max(self.n_items, 1))
            lines.append(f"    {bucket}: {count:4d}  {bar}")
        if self.per_category_difficulty:
            lines.append("  Per-category mean difficulty:")
            for cat, diff in sorted(self.per_category_difficulty.items()):
                lines.append(f"    {cat:<30} {diff:.3f}")
        return "\n".join(lines)


class BenchmarkMetrics:
    """
    Compute quality metrics for a benchmark item set.

    Args:
        items: List of BenchmarkItem objects
        confidence_threshold: Minimum label confidence to be considered "high confidence"
    """

    def __init__(self, items: list, confidence_threshold: float = 0.8):
        self.items = items
        self.confidence_threshold = confidence_threshold

    def compute(self) -> MetricsReport:
        n = len(self.items)
        difficulties = [
            item.irt_difficulty if item.irt_difficulty is not None else item.difficulty_estimate
            for item in self.items
        ]

        mean_d = sum(difficulties) / max(n, 1)
        std_d = math.sqrt(sum((d - mean_d) ** 2 for d in difficulties) / max(n, 1))
        median_d = sorted(difficulties)[n // 2] if n > 0 else 0.0

        # Difficulty histogram (normalized to 0-1 range from IRT b params which can be -4 to 4)
        normed = [self._normalize_difficulty(d) for d in difficulties]
        hist = {"0.0-0.2": 0, "0.2-0.4": 0, "0.4-0.6": 0, "0.6-0.8": 0, "0.8-1.0": 0}
        for d in normed:
            if d < 0.2:      hist["0.0-0.2"] += 1
            elif d < 0.4:    hist["0.2-0.4"] += 1
            elif d < 0.6:    hist["0.4-0.6"] += 1
            elif d < 0.8:    hist["0.6-0.8"] += 1
            else:            hist["0.8-1.0"] += 1

        # Label confidence: derived from reviewer_labels agreement
        n_low = 0
        n_high = 0
        for item in self.items:
            conf = self._label_confidence(item.reviewer_labels)
            if conf < self.confidence_threshold:
                n_low += 1
            else:
                n_high += 1

        # Per-category difficulty
        category_difficulties: dict[str, list[float]] = {}
        for item, d in zip(self.items, difficulties):
            cat = item.metadata.get("category", item.domain)
            category_difficulties.setdefault(cat, []).append(d)
        per_cat = {
            cat: sum(vals) / len(vals)
            for cat, vals in category_difficulties.items()
        }

        # Fleiss' kappa across all items
        all_labels = [item.reviewer_labels for item in self.items if item.reviewer_labels]
        kappa = self._fleiss_kappa(all_labels) if all_labels else 0.0

        return MetricsReport(
            n_items=n,
            fleiss_kappa=kappa,
            mean_difficulty=mean_d,
            std_difficulty=std_d,
            median_difficulty=median_d,
            n_low_confidence=n_low,
            n_high_confidence=n_high,
            confidence_threshold=self.confidence_threshold,
            difficulty_histogram=hist,
            per_category_difficulty=per_cat,
        )

    @staticmethod
    def _normalize_difficulty(d: float) -> float:
        """Map IRT b parameter (typically -4 to 4) to 0-1 range."""
        return max(0.0, min(1.0, (d + 4.0) / 8.0))

    @staticmethod
    def _label_confidence(labels: list[str]) -> float:
        """Confidence as fraction of raters agreeing with the majority label."""
        if not labels:
            return 0.0
        counts = Counter(labels)
        majority_count = counts.most_common(1)[0][1]
        return majority_count / len(labels)

    @staticmethod
    def _fleiss_kappa(ratings_list: list[list[str]]) -> float:
        """
        Compute Fleiss' kappa for a list of items, each with a list of categorical labels.
        Handles variable number of raters per item.
        """
        if not ratings_list:
            return 0.0

        # Collect all unique categories
        all_cats = sorted({label for labels in ratings_list for label in labels})
        if len(all_cats) < 2:
            return 1.0

        n_items = len(ratings_list)
        n_raters = max(len(labels) for labels in ratings_list)
        if n_raters < 2:
            return 0.0

        # Build rating matrix: n_items x n_categories
        n_cats = len(all_cats)
        cat_idx = {c: i for i, c in enumerate(all_cats)}
        matrix = [[0] * n_cats for _ in range(n_items)]
        n_per_item = []

        for i, labels in enumerate(ratings_list):
            for label in labels:
                if label in cat_idx:
                    matrix[i][cat_idx[label]] += 1
            n_per_item.append(len(labels))

        # Per-item observed agreement P_i
        P_i = []
        for i, row in enumerate(matrix):
            n_i = n_per_item[i]
            if n_i < 2:
                P_i.append(1.0)
                continue
            total = sum(row[j] * (row[j] - 1) for j in range(n_cats))
            P_i.append(total / (n_i * (n_i - 1)))

        P_bar = sum(P_i) / n_items

        # Overall category proportions p_j
        total_ratings = sum(n_per_item)
        p_j = [
            sum(matrix[i][j] for i in range(n_items)) / total_ratings
            for j in range(n_cats)
        ]

        P_e = sum(pj ** 2 for pj in p_j)

        if P_e == 1.0:
            return 1.0
        return round((P_bar - P_e) / (1.0 - P_e), 4)
