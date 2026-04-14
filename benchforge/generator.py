"""
benchforge/generator.py

LLM-based benchmark item generation.
Generates multiple-choice and free-form items across configurable domains
and difficulty levels using structured prompting.
"""

from __future__ import annotations

import json
import logging
import uuid
from dataclasses import dataclass, field
from typing import Optional

logger = logging.getLogger(__name__)

DOMAIN_SYSTEM_PROMPTS = {
    "machine_learning": (
        "You are an expert machine learning researcher creating challenging but fair "
        "evaluation questions for LLM benchmarks. Questions should test genuine understanding, "
        "not surface pattern matching."
    ),
    "reasoning": (
        "You are creating logical reasoning and commonsense benchmark items for LLM evaluation. "
        "Items should require multi-step reasoning and not be solvable by keyword matching."
    ),
    "coding": (
        "You are creating coding benchmark items for evaluating LLMs on programming tasks. "
        "Include a mix of bug-finding, code completion, and algorithm design questions."
    ),
    "general": (
        "You are creating high-quality benchmark items for evaluating large language models "
        "across a broad range of topics and difficulty levels."
    ),
}


@dataclass
class BenchmarkItem:
    item_id: str
    domain: str
    question: str
    answer: str
    distractors: list[str]          # Wrong answer choices (for MCQ)
    difficulty_estimate: float      # 0.0 (easy) to 1.0 (hard), initial estimate
    item_type: str                  # "mcq" or "free_form"
    metadata: dict = field(default_factory=dict)

    # Set after IRT calibration
    irt_difficulty: Optional[float] = None
    irt_discrimination: Optional[float] = None

    # Set after contamination scan
    contamination_score: Optional[float] = None
    contamination_flagged: bool = False

    # Set after review
    review_status: str = "pending"   # pending | approved | rejected
    reviewer_labels: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "item_id": self.item_id,
            "domain": self.domain,
            "question": self.question,
            "answer": self.answer,
            "distractors": self.distractors,
            "difficulty_estimate": self.difficulty_estimate,
            "item_type": self.item_type,
            "irt_difficulty": self.irt_difficulty,
            "irt_discrimination": self.irt_discrimination,
            "contamination_score": self.contamination_score,
            "contamination_flagged": self.contamination_flagged,
            "review_status": self.review_status,
            "metadata": self.metadata,
        }

    @classmethod
    def from_dict(cls, d: dict) -> "BenchmarkItem":
        return cls(
            item_id=d["item_id"],
            domain=d["domain"],
            question=d["question"],
            answer=d["answer"],
            distractors=d.get("distractors", []),
            difficulty_estimate=d.get("difficulty_estimate", 0.5),
            item_type=d.get("item_type", "mcq"),
            metadata=d.get("metadata", {}),
            irt_difficulty=d.get("irt_difficulty"),
            irt_discrimination=d.get("irt_discrimination"),
            contamination_score=d.get("contamination_score"),
            contamination_flagged=d.get("contamination_flagged", False),
            review_status=d.get("review_status", "pending"),
        )


class ItemGenerator:
    """
    Generate benchmark items using an LLM.

    Args:
        model: LLM model to use for generation
        domain: Domain for generation (machine_learning, reasoning, coding, general)
        n_distractors: Number of wrong answer choices per MCQ item
        client: Optional pre-initialized LLM client
    """

    def __init__(
        self,
        model: str = "gpt-4o",
        domain: str = "general",
        n_distractors: int = 3,
        client=None,
    ):
        self.model = model
        self.domain = domain
        self.n_distractors = n_distractors
        self._client = client or self._init_client()

    def _init_client(self):
        if self.model.startswith("gpt") or self.model.startswith("o"):
            from openai import OpenAI
            return OpenAI()
        if self.model.startswith("claude"):
            import anthropic
            return anthropic.Anthropic()
        raise ValueError(f"Unsupported model: {self.model}")

    def generate(
        self,
        n: int = 10,
        difficulty_range: tuple[float, float] = (0.2, 0.8),
        item_type: str = "mcq",
    ) -> list[BenchmarkItem]:
        """
        Generate n benchmark items.

        Args:
            n: Number of items to generate
            difficulty_range: (min, max) difficulty range for generated items
            item_type: "mcq" for multiple choice, "free_form" for open-ended

        Returns:
            List of BenchmarkItem objects
        """
        items = []
        batch_size = min(5, n)
        batches = (n + batch_size - 1) // batch_size

        for batch_idx in range(batches):
            count = min(batch_size, n - len(items))
            prompt = self._build_generation_prompt(count, difficulty_range, item_type)
            try:
                raw = self._call_model(prompt)
                batch_items = self._parse_generated_items(raw, item_type, difficulty_range)
                items.extend(batch_items)
                logger.info(f"Batch {batch_idx+1}/{batches}: generated {len(batch_items)} items")
            except Exception as e:
                logger.error(f"Generation batch {batch_idx+1} failed: {e}")

        return items[:n]

    def _build_generation_prompt(
        self,
        n: int,
        difficulty_range: tuple[float, float],
        item_type: str,
    ) -> str:
        system = DOMAIN_SYSTEM_PROMPTS.get(self.domain, DOMAIN_SYSTEM_PROMPTS["general"])
        difficulty_desc = f"difficulty level {difficulty_range[0]:.1f}-{difficulty_range[1]:.1f} (0=trivial, 1=expert)"

        if item_type == "mcq":
            format_desc = f"""Each item must have:
- "question": the question text
- "answer": the correct answer string
- "distractors": list of {self.n_distractors} plausible but incorrect answer choices
- "difficulty_estimate": float between {difficulty_range[0]} and {difficulty_range[1]}
- "explanation": brief explanation of why the answer is correct"""
        else:
            format_desc = """Each item must have:
- "question": the question or prompt
- "answer": a complete reference answer
- "difficulty_estimate": float between 0 and 1
- "explanation": brief grading guidance"""

        return f"""{system}

Generate exactly {n} benchmark items for the domain "{self.domain}" at {difficulty_desc}.

Respond ONLY with a JSON array of {n} objects. Each object must follow this schema:
{format_desc}

Important:
- Questions must be unambiguous and have exactly one correct answer
- Distractors should be plausible and require genuine knowledge to eliminate
- Do not generate questions that can be answered by keyword matching
- Vary difficulty within the specified range

Respond ONLY with the JSON array, no preamble or explanation."""

    def _call_model(self, prompt: str) -> str:
        if self.model.startswith("gpt") or self.model.startswith("o"):
            resp = self._client.chat.completions.create(
                model=self.model,
                messages=[{"role": "user", "content": prompt}],
                temperature=0.8,
                max_tokens=4096,
            )
            return resp.choices[0].message.content
        if self.model.startswith("claude"):
            resp = self._client.messages.create(
                model=self.model,
                messages=[{"role": "user", "content": prompt}],
                temperature=0.8,
                max_tokens=4096,
            )
            return resp.content[0].text
        raise ValueError(f"Unsupported model: {self.model}")

    def _parse_generated_items(
        self,
        raw: str,
        item_type: str,
        difficulty_range: tuple[float, float],
    ) -> list[BenchmarkItem]:
        start = raw.find("[")
        end = raw.rfind("]") + 1
        if start == -1:
            logger.warning("No JSON array found in generation response")
            return []
        try:
            parsed = json.loads(raw[start:end])
        except json.JSONDecodeError as e:
            logger.warning(f"Failed to parse generation response: {e}")
            return []

        items = []
        for obj in parsed:
            try:
                item = BenchmarkItem(
                    item_id=str(uuid.uuid4())[:8],
                    domain=self.domain,
                    question=obj["question"],
                    answer=obj["answer"],
                    distractors=obj.get("distractors", []),
                    difficulty_estimate=float(obj.get("difficulty_estimate", 0.5)),
                    item_type=item_type,
                    metadata={"explanation": obj.get("explanation", "")},
                )
                items.append(item)
            except (KeyError, ValueError) as e:
                logger.warning(f"Skipping malformed item: {e}")

        return items
