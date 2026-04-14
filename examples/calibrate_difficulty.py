"""
examples/calibrate_difficulty.py

Calibrate item difficulty using 2PL IRT from a pilot response matrix.

The response matrix can be collected by having a pilot pool of respondents
(human annotators, model samples, or a smaller eval model) attempt all items.

Usage:
    python examples/calibrate_difficulty.py
"""

import json
import numpy as np
from benchforge.generator import BenchmarkItem
from benchforge.irt import IRTCalibrator
from benchforge.metrics import BenchmarkMetrics


# Load items
with open("tests/fixtures/sample_items.json") as f:
    raw = json.load(f)
items = [BenchmarkItem.from_dict(d) for d in raw]

print(f"Loaded {len(items)} items for IRT calibration")
print("Pre-calibration difficulty estimates (from generation):")
for item in items:
    print(f"  [{item.item_id}] estimated difficulty: {item.difficulty_estimate:.2f}")

# Simulate pilot response matrix (replace with real data in production)
rng = np.random.default_rng(0)
n_respondents = 300
n_items = len(items)
# Simulate: harder items (higher difficulty_estimate) have lower correct rates
correct_probs = np.array([1 - item.difficulty_estimate for item in items])
response_matrix = rng.binomial(1, correct_probs, (n_respondents, n_items)).astype(float)

print(f"\nSimulated response matrix: {n_respondents} respondents x {n_items} items")
print(f"Empirical correct rates: {response_matrix.mean(axis=0).round(2)}")

# Run IRT calibration
calibrator = IRTCalibrator(model="2pl", n_iter=150, tol=1e-4)
calibrated_items, report = calibrator.fit(items, response_matrix)

print(f"\n{report.summary()}")

print("\nPer-item IRT parameters:")
print(f"  {'Item ID':<12} {'Difficulty (b)':<18} {'Discrimination (a)':<20} {'Poor disc?'}")
print("  " + "-" * 60)
for item in sorted(calibrated_items, key=lambda x: x.irt_difficulty):
    flag = "  <-- consider removing" if item.irt_discrimination < 0.5 else ""
    print(f"  {item.item_id:<12} {item.irt_difficulty:>+.3f}{'':9} {item.irt_discrimination:.3f}{flag}")

# Flag poor items
poor_disc = [i for i in calibrated_items if i.irt_discrimination < 0.5]
if poor_disc:
    print(f"\nWarning: {len(poor_disc)} items have discrimination < 0.5 and may need revision.")

# Compute metrics after calibration
metrics = BenchmarkMetrics(calibrated_items)
report_m = metrics.compute()
print(f"\n{report_m.summary()}")
