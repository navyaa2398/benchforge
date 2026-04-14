"""
benchforge/contamination.py

Contamination detection via dense retrieval.

Pipeline:
  1. Encode all corpus documents into a FAISS index at startup
  2. Encode each benchmark item question
  3. Run approximate nearest-neighbor (ANN) search
  4. Flag items whose max cosine similarity to any corpus doc exceeds threshold

Reference:
    Golchin & Surdeanu, "Time Travel in LLMs: Tracing Data Contamination in Large Language Models" (ICLR 2024)
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import numpy as np

logger = logging.getLogger(__name__)


@dataclass
class FlaggedItem:
    item_id: str
    question: str
    max_similarity: float
    nearest_corpus_text: str
    corpus_doc_id: str


@dataclass
class ContaminationReport:
    total: int
    n_contaminated: int
    contamination_rate: float
    threshold: float
    flagged_items: list[FlaggedItem]
    similarity_histogram: dict[str, int] = field(default_factory=dict)

    def save(self, path: str) -> None:
        with open(path, "w") as f:
            json.dump({
                "total": self.total,
                "n_contaminated": self.n_contaminated,
                "contamination_rate": self.contamination_rate,
                "threshold": self.threshold,
                "flagged_items": [
                    {
                        "item_id": fi.item_id,
                        "question": fi.question,
                        "max_similarity": fi.max_similarity,
                        "nearest_corpus_text": fi.nearest_corpus_text[:200],
                        "corpus_doc_id": fi.corpus_doc_id,
                    }
                    for fi in self.flagged_items
                ],
            }, f, indent=2)
        logger.info(f"Contamination report saved to {path}")

    def summary(self) -> str:
        return (
            f"ContaminationReport: {self.n_contaminated}/{self.total} flagged "
            f"({self.contamination_rate*100:.1f}%) at threshold={self.threshold}"
        )


class ContaminationDetector:
    """
    Detect benchmark contamination via dense retrieval against a training corpus.

    Args:
        corpus_path: Path to JSONL file where each line has {"id": ..., "text": ...}
        threshold: Cosine similarity threshold above which an item is flagged (default 0.85)
        model_name: Sentence-Transformers model to use for encoding
        batch_size: Encoding batch size
    """

    def __init__(
        self,
        corpus_path: str,
        threshold: float = 0.85,
        model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
        batch_size: int = 256,
    ):
        self.corpus_path = Path(corpus_path)
        self.threshold = threshold
        self.model_name = model_name
        self.batch_size = batch_size

        self._encoder = None
        self._index = None
        self._corpus_texts: list[str] = []
        self._corpus_ids: list[str] = []

    def _load_encoder(self):
        try:
            from sentence_transformers import SentenceTransformer
            self._encoder = SentenceTransformer(self.model_name)
            logger.info(f"Loaded encoder: {self.model_name}")
        except ImportError:
            raise ImportError(
                "sentence-transformers required: pip install sentence-transformers"
            )

    def _build_index(self) -> None:
        try:
            import faiss
        except ImportError:
            raise ImportError("faiss required: pip install faiss-cpu")

        logger.info(f"Building FAISS index from corpus: {self.corpus_path}")
        self._corpus_texts = []
        self._corpus_ids = []

        with open(self.corpus_path) as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                doc = json.loads(line)
                self._corpus_texts.append(doc.get("text", ""))
                self._corpus_ids.append(str(doc.get("id", len(self._corpus_ids))))

        logger.info(f"Encoding {len(self._corpus_texts)} corpus documents...")
        corpus_embeddings = self._encoder.encode(
            self._corpus_texts,
            batch_size=self.batch_size,
            show_progress_bar=True,
            normalize_embeddings=True,
        )
        corpus_embeddings = corpus_embeddings.astype(np.float32)
        dim = corpus_embeddings.shape[1]

        # Inner product on L2-normalized vectors = cosine similarity
        self._index = faiss.IndexFlatIP(dim)
        self._index.add(corpus_embeddings)
        logger.info(f"FAISS index built: {self._index.ntotal} vectors, dim={dim}")

    def scan(self, items) -> ContaminationReport:
        """
        Scan benchmark items for contamination against the corpus.

        Args:
            items: List of BenchmarkItem objects

        Returns:
            ContaminationReport with flagged items and similarity scores
        """
        if self._encoder is None:
            self._load_encoder()
        if self._index is None:
            self._build_index()

        questions = [item.question for item in items]
        logger.info(f"Encoding {len(questions)} benchmark items...")

        item_embeddings = self._encoder.encode(
            questions,
            batch_size=self.batch_size,
            show_progress_bar=False,
            normalize_embeddings=True,
        ).astype(np.float32)

        # Search for top-1 nearest neighbor per item
        similarities, indices = self._index.search(item_embeddings, k=1)

        flagged_items = []
        sim_buckets = {"0.0-0.5": 0, "0.5-0.7": 0, "0.7-0.85": 0, "0.85-1.0": 0}

        for i, (item, sim_row, idx_row) in enumerate(zip(items, similarities, indices)):
            sim = float(sim_row[0])
            corpus_idx = int(idx_row[0])

            # Update histogram
            if sim < 0.5:
                sim_buckets["0.0-0.5"] += 1
            elif sim < 0.7:
                sim_buckets["0.5-0.7"] += 1
            elif sim < 0.85:
                sim_buckets["0.7-0.85"] += 1
            else:
                sim_buckets["0.85-1.0"] += 1

            item.contamination_score = sim

            if sim >= self.threshold:
                item.contamination_flagged = True
                flagged_items.append(FlaggedItem(
                    item_id=item.item_id,
                    question=item.question,
                    max_similarity=sim,
                    nearest_corpus_text=self._corpus_texts[corpus_idx],
                    corpus_doc_id=self._corpus_ids[corpus_idx],
                ))

        n_contaminated = len(flagged_items)
        return ContaminationReport(
            total=len(items),
            n_contaminated=n_contaminated,
            contamination_rate=n_contaminated / max(len(items), 1),
            threshold=self.threshold,
            flagged_items=flagged_items,
            similarity_histogram=sim_buckets,
        )
