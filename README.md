# BenchForge: Benchmark Construction and Contamination Detection Toolkit

BenchForge is an end-to-end toolkit for building high-quality LLM evaluation benchmarks. It covers the full benchmark lifecycle: automated item generation, human-in-the-loop review workflows, difficulty calibration using Item Response Theory (IRT), and contamination detection via semantic similarity search against training corpora.

---

## Features

- Automated benchmark item generation via LLM prompting (configurable templates per domain)
- Human-in-the-loop review workflow with annotation queue and adjudication logic
- Difficulty calibration using 2-Parameter Item Response Theory (2PL IRT)
- Contamination detection: dense retrieval (Sentence-Transformers + FAISS) against training corpora
- Benchmark quality metrics: Fleiss' kappa, label confidence distributions, per-category difficulty histograms
- Export to standard formats: JSON, JSONL, HuggingFace datasets
- SQL-backed item store (PostgreSQL/SQLite) with full audit trail

---

## Project Structure

```
benchforge/
├── benchforge/
│   ├── __init__.py
│   ├── generator.py          # LLM-based item generation
│   ├── reviewer.py           # Human-in-the-loop review queue
│   ├── irt.py                # Item Response Theory calibration (2PL)
│   ├── contamination.py      # Dense retrieval contamination detection
│   ├── metrics.py            # Benchmark quality metrics (kappa, difficulty, confidence)
│   ├── store.py              # SQL-backed item storage
│   └── exporter.py           # Export to JSON/JSONL/HuggingFace
├── tests/
│   ├── test_irt.py
│   ├── test_contamination.py
│   ├── test_metrics.py
│   └── fixtures/
│       ├── sample_items.json
│       └── sample_corpus.jsonl
├── examples/
│   ├── build_benchmark.py
│   ├── detect_contamination.py
│   └── calibrate_difficulty.py
├── configs/
│   └── benchforge_config.yaml
├── requirements.txt
├── setup.py
└── README.md
```

---

## Quickstart

### Installation

```bash
git clone https://github.com/avaibhav/benchforge.git
cd benchforge
pip install -e .
```

### Generate Items

```python
from benchforge.generator import ItemGenerator

generator = ItemGenerator(model="gpt-4o", domain="machine_learning")
items = generator.generate(n=100, difficulty_range=(0.3, 0.9))
# Returns list of BenchmarkItem objects
```

### Detect Contamination

```python
from benchforge.contamination import ContaminationDetector

detector = ContaminationDetector(corpus_path="corpus.jsonl", threshold=0.85)
report = detector.scan(items)

print(f"Contaminated: {report.n_contaminated}/{report.total} ({report.contamination_rate*100:.1f}%)")
for flagged in report.flagged_items:
    print(f"  [{flagged.item_id}] similarity={flagged.max_similarity:.3f} -> '{flagged.nearest_corpus_text[:80]}'")
```

### Calibrate Difficulty

```python
from benchforge.irt import IRTCalibrator

calibrator = IRTCalibrator()
calibrated_items = calibrator.fit(items, response_matrix)  # response_matrix: n_respondents x n_items
for item in calibrated_items[:5]:
    print(f"  {item.item_id}: difficulty={item.irt_difficulty:.3f}, discrimination={item.irt_discrimination:.3f}")
```

### Compute Benchmark Quality Metrics

```python
from benchforge.metrics import BenchmarkMetrics

metrics = BenchmarkMetrics(items)
report = metrics.compute()
print(f"Fleiss kappa:         {report.fleiss_kappa:.4f}")
print(f"Mean difficulty:      {report.mean_difficulty:.3f}")
print(f"Difficulty std:       {report.difficulty_std:.3f}")
print(f"Low-confidence items: {report.n_low_confidence}")
```

---

## Contamination Detection

BenchForge uses dense retrieval to identify benchmark items that may appear (verbatim or paraphrased) in model pre-training corpora:

```
Item text -> Sentence-Transformer embedding -> FAISS ANN search -> Corpus hits -> Similarity threshold filter
```

Items with cosine similarity above the threshold (default 0.85) are flagged as potentially contaminated. A contamination report is produced with per-item similarity scores and nearest corpus matches.

```python
detector = ContaminationDetector(
    corpus_path="pretraining_corpus.jsonl",
    threshold=0.85,
    model_name="sentence-transformers/all-MiniLM-L6-v2",
    batch_size=256,
)
report = detector.scan(items)
report.save("contamination_report.json")
```

---

## IRT Calibration

2-Parameter Logistic (2PL) IRT models each item with:
- **Difficulty (b)**: How hard the item is (higher = harder)
- **Discrimination (a)**: How well the item differentiates high vs. low ability respondents

```python
calibrator = IRTCalibrator(model="2pl", n_iter=500)
calibrated = calibrator.fit(items, response_matrix)

# Filter to keep only well-discriminating items
good_items = [i for i in calibrated if i.irt_discrimination > 0.5]
```

---

## Export

```python
from benchforge.exporter import BenchmarkExporter

exporter = BenchmarkExporter(items)
exporter.to_jsonl("benchmark.jsonl")
exporter.to_hf_dataset("my_benchmark")   # Pushes to HuggingFace Hub
```

---

## Running Tests

```bash
pytest tests/ -v --cov=benchforge --cov-report=term-missing
```

---

## License

MIT
