"""
examples/build_benchmark.py

End-to-end benchmark construction pipeline:
  1. Generate items via LLM
  2. Scan for contamination
  3. Calibrate difficulty with IRT
  4. Compute quality metrics
  5. Export to JSONL

Usage:
    OPENAI_API_KEY=your_key python examples/build_benchmark.py
"""

from benchforge import (
    ItemGenerator, ContaminationDetector,
    IRTCalibrator, BenchmarkMetrics, BenchmarkExporter
)
import numpy as np

# ── 1. Generate items ─────────────────────────────────────────────────────────
print("Step 1: Generating benchmark items...")
generator = ItemGenerator(model="gpt-4o", domain="machine_learning", n_distractors=3)
items = generator.generate(n=50, difficulty_range=(0.2, 0.9))
print(f"  Generated {len(items)} items")

# ── 2. Contamination detection ────────────────────────────────────────────────
print("\nStep 2: Scanning for contamination...")
detector = ContaminationDetector(
    corpus_path="corpus.jsonl",   # your pretraining corpus
    threshold=0.85,
)
cont_report = detector.scan(items)
print(f"  {cont_report.summary()}")

# Remove contaminated items
clean_items = [i for i in items if not i.contamination_flagged]
print(f"  {len(clean_items)} clean items remaining")

# ── 3. IRT calibration (requires response data) ───────────────────────────────
print("\nStep 3: Calibrating difficulty with IRT...")
# In practice, collect responses from a pilot population.
# Here we simulate a response matrix for demonstration.
rng = np.random.default_rng(42)
n_respondents = 200
n_items = len(clean_items)
probs = np.array([i.difficulty_estimate for i in clean_items])
# Flip: high difficulty_estimate -> low P(correct)
response_matrix = rng.binomial(1, 1 - probs, (n_respondents, n_items)).astype(float)

calibrator = IRTCalibrator(n_iter=100)
calibrated_items, irt_report = calibrator.fit(clean_items, response_matrix)
print(irt_report.summary())

# ── 4. Quality metrics ────────────────────────────────────────────────────────
print("\nStep 4: Computing benchmark quality metrics...")
metrics = BenchmarkMetrics(calibrated_items)
report = metrics.compute()
print(report.summary())

# ── 5. Export ─────────────────────────────────────────────────────────────────
print("\nStep 5: Exporting benchmark...")
exporter = BenchmarkExporter(calibrated_items)
exporter.to_jsonl("benchmark_output.jsonl")
exporter.to_json("benchmark_output.json")
print(f"\nExport stats: {exporter.summary_stats()}")
print("\nDone.")
