"""Evaluate the three strategies on a JSON dataset."""
import json
import re
import unicodedata
from functools import lru_cache
from pathlib import Path

import pandas as pd

from . import prompts
from .pipeline import STRATEGIES


def normalize(text: str) -> str:
    text = unicodedata.normalize("NFKC", text).lower()  # e.g. subscript digits
    return " ".join(re.sub(r"[^a-z0-9]+", " ", text).split())


def judge_answer(accepted: list[str], predicted: str, llm) -> tuple[bool, str]:
    """Ask the model whether the prediction matches; return (verdict, raw reply)."""
    if not predicted.strip():
        return False, ""
    reply = llm(prompts.judge_prompt(accepted, predicted)).strip()
    return reply.lower().startswith("true"), reply


@lru_cache(maxsize=1)
def _encoder():
    try:
        import tiktoken
        return tiktoken.get_encoding("cl100k_base")
    except Exception:  # not installed, or the encoding cannot be downloaded
        return None


def count_tokens(text: str) -> int:
    """Approximate size of the retrieved context (word count without tiktoken)."""
    encoder = _encoder()
    return len(encoder.encode(text)) if encoder else len(text.split())


def load_dataset(path: Path) -> list[dict]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def evaluate(dataset: list[dict], llm, retriever) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return (summary, per-question results). Unscorable items have no answers."""
    rows = []
    for name, strategy in STRATEGIES.items():
        for item in dataset:
            result = strategy(item["question"], llm, retriever)
            correct, verdict = (judge_answer(item["answers"], result["answer"], llm)
                                if item["answers"] else (None, ""))
            rows.append({
                "method": name,
                "question": item["question"],
                "predicted_answer": result["answer"],
                "gold_answers": " | ".join(item["answers"]),
                "answer_correct": correct,
                "judge_reply": verdict,
                "needs_retrieval": item["needs_retrieval"],
                "decision": result["decision"],
                "retrieved_title": result["retrieved_title"],
                "context_tokens": count_tokens(result["context"]),
            })
    detailed = pd.DataFrame(rows)
    summary = []
    for name, group in detailed.groupby("method", sort=False):
        scored = group["answer_correct"].dropna()
        summary.append({
            "method": name,
            "answer_accuracy": round(float(scored.astype(float).mean()), 3),
            "scored_questions": len(scored),
            "avg_context_tokens": round(float(group["context_tokens"].mean()), 1),
            "routing_accuracy": (round(float((group["decision"] == group["needs_retrieval"]).mean()), 3)
                                 if name == "adaptive_rag" else None),
        })
    return pd.DataFrame(summary), detailed
