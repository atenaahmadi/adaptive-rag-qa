"""Evaluate the three strategies on a JSON dataset."""
import json
import re
import unicodedata
from pathlib import Path

import pandas as pd

from .pipeline import STRATEGIES


def normalize(text: str) -> str:
    text = unicodedata.normalize("NFKC", text).lower()  # e.g. subscript digits
    return " ".join(re.sub(r"[^a-z0-9]+", " ", text).split())


def answer_matches(accepted: list[str], predicted: str) -> bool:
    """True if any accepted answer appears as whole words in the prediction."""
    haystack = f" {normalize(predicted)} "
    return any(f" {normalize(a)} " in haystack for a in accepted if normalize(a))


def load_dataset(path: Path) -> list[dict]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def evaluate(dataset: list[dict], llm, retriever) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return (summary, per-question results). Unscorable items have no answers."""
    rows = []
    for name, strategy in STRATEGIES.items():
        for item in dataset:
            result = strategy(item["question"], llm, retriever)
            rows.append({
                "method": name,
                "question": item["question"],
                "predicted_answer": result["answer"],
                "answer_correct": (answer_matches(item["answers"], result["answer"])
                                   if item["answers"] else None),
                "needs_retrieval": item["needs_retrieval"],
                "decision": result["decision"],
                "retrieved_title": result["retrieved_title"],
            })
    detailed = pd.DataFrame(rows)
    summary = []
    for name, group in detailed.groupby("method", sort=False):
        scored = group["answer_correct"].dropna()
        summary.append({
            "method": name,
            "answer_accuracy": round(float(scored.astype(float).mean()), 3),
            "scored_questions": len(scored),
            "routing_accuracy": (round(float((group["decision"] == group["needs_retrieval"]).mean()), 3)
                                 if name == "adaptive_rag" else None),
        })
    return pd.DataFrame(summary), detailed
