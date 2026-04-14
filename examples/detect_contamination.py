"""
examples/detect_contamination.py

Standalone contamination detection against a pre-training corpus.
Loads an existing benchmark JSONL and scans each item.

Usage:
    python examples/detect_contamination.py \
        --benchmark benchmark.jsonl \
        --corpus pretraining_corpus.jsonl \
        --threshold 0.85 \
        --output contamination_report.json
"""

import argparse
import json
from benchforge.generator import BenchmarkItem
from benchforge.contamination import ContaminationDetector


def main():
    parser = argparse.ArgumentParser(description="Detect benchmark contamination")
    parser.add_argument("--benchmark", default="tests/fixtures/sample_items.json")
    parser.add_argument("--corpus", default="tests/fixtures/sample_corpus.jsonl")
    parser.add_argument("--threshold", type=float, default=0.85)
    parser.add_argument("--output", default="contamination_report.json")
    args = parser.parse_args()

    # Load benchmark items
    with open(args.benchmark) as f:
        raw = json.load(f)
    items = [BenchmarkItem.from_dict(d) for d in raw]
    print(f"Loaded {len(items)} benchmark items from {args.benchmark}")

    # Run contamination scan
    detector = ContaminationDetector(
        corpus_path=args.corpus,
        threshold=args.threshold,
        model_name="sentence-transformers/all-MiniLM-L6-v2",
        batch_size=128,
    )
    report = detector.scan(items)

    print(f"\n{report.summary()}")
    print(f"\nSimilarity distribution:")
    for bucket, count in sorted(report.similarity_histogram.items()):
        bar = "#" * (count * 30 // max(len(items), 1))
        print(f"  {bucket}: {count:4d}  {bar}")

    if report.flagged_items:
        print(f"\nFlagged items (top 5):")
        for fi in report.flagged_items[:5]:
            print(f"  [{fi.item_id}] similarity={fi.max_similarity:.3f}")
            print(f"    Question:      {fi.question[:80]}")
            print(f"    Nearest match: {fi.nearest_corpus_text[:80]}")

    report.save(args.output)
    print(f"\nFull report saved to {args.output}")


if __name__ == "__main__":
    main()
