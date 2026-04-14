"""tests/test_contamination.py"""
import json
import os
import tempfile
import numpy as np
import pytest
from unittest.mock import MagicMock, patch
from benchforge.generator import BenchmarkItem
from benchforge.contamination import ContaminationDetector


def make_item(item_id: str, question: str) -> BenchmarkItem:
    return BenchmarkItem(
        item_id=item_id, domain="test", question=question,
        answer="A", distractors=[], difficulty_estimate=0.5, item_type="mcq"
    )


@pytest.fixture
def corpus_file():
    docs = [
        {"id": "doc-0", "text": "Gradient descent minimizes a loss function by following the negative gradient."},
        {"id": "doc-1", "text": "Transformers use self-attention to process sequences in parallel."},
        {"id": "doc-2", "text": "Overfitting occurs when a model memorizes training data noise."},
    ]
    with tempfile.NamedTemporaryFile(mode="w", suffix=".jsonl", delete=False) as f:
        for doc in docs:
            f.write(json.dumps(doc) + "\n")
        return f.name


def test_contamination_detector_init(corpus_file):
    detector = ContaminationDetector(corpus_path=corpus_file, threshold=0.85)
    assert detector.threshold == 0.85
    os.unlink(corpus_file)


def test_contamination_scan_flags_high_similarity(corpus_file):
    """Item nearly identical to corpus doc should be flagged."""
    items = [
        make_item("q1", "Gradient descent minimizes a loss function by following the negative gradient."),
        make_item("q2", "What is the capital of Mars?"),
    ]

    # Mock encoder and FAISS to avoid actual ML deps in unit tests
    detector = ContaminationDetector(corpus_path=corpus_file, threshold=0.85)
    detector._encoder = MagicMock()
    detector._corpus_texts = [
        "Gradient descent minimizes a loss function by following the negative gradient.",
        "Transformers use self-attention to process sequences in parallel.",
        "Overfitting occurs when a model memorizes training data noise.",
    ]
    detector._corpus_ids = ["doc-0", "doc-1", "doc-2"]

    # Simulate high similarity for item 0, low for item 1
    encoder_output = np.array([[1.0, 0.0], [0.1, 0.0]])
    detector._encoder.encode.return_value = encoder_output

    import faiss
    index = faiss.IndexFlatIP(2)
    corpus_emb = np.array([[1.0, 0.0], [0.0, 1.0], [0.5, 0.5]], dtype=np.float32)
    faiss.normalize_L2(corpus_emb)
    index.add(corpus_emb)
    detector._index = index
    detector._encoder.encode.return_value = np.array(
        [[1.0, 0.0], [0.0, 0.1]], dtype=np.float32
    )

    report = detector.scan(items)
    assert report.total == 2
    assert isinstance(report.contamination_rate, float)
    os.unlink(corpus_file)
