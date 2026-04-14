"""
benchforge/exporter.py

Export benchmark items to standard formats.
"""

from __future__ import annotations
import json
import logging
from pathlib import Path

logger = logging.getLogger(__name__)


class BenchmarkExporter:
    def __init__(self, items: list):
        self.items = items

    def to_jsonl(self, path: str) -> None:
        with open(path, "w") as f:
            for item in self.items:
                f.write(json.dumps(item.to_dict()) + "\n")
        logger.info(f"Exported {len(self.items)} items to {path}")

    def to_json(self, path: str) -> None:
        with open(path, "w") as f:
            json.dump([item.to_dict() for item in self.items], f, indent=2)
        logger.info(f"Exported {len(self.items)} items to {path}")

    def to_hf_dataset(self, dataset_name: str, split: str = "test") -> None:
        try:
            from datasets import Dataset
        except ImportError:
            raise ImportError("datasets required: pip install datasets")

        records = [item.to_dict() for item in self.items]
        ds = Dataset.from_list(records)
        ds.push_to_hub(dataset_name, split=split)
        logger.info(f"Pushed {len(self.items)} items to HuggingFace Hub as '{dataset_name}'")

    def summary_stats(self) -> dict:
        total = len(self.items)
        approved = sum(1 for i in self.items if i.review_status == "approved")
        contaminated = sum(1 for i in self.items if i.contamination_flagged)
        calibrated = sum(1 for i in self.items if i.irt_difficulty is not None)
        return {
            "total": total,
            "approved": approved,
            "rejected": sum(1 for i in self.items if i.review_status == "rejected"),
            "pending": total - approved,
            "contaminated": contaminated,
            "calibrated": calibrated,
        }
