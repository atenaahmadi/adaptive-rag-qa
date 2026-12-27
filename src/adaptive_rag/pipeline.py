"""The three strategies: never, always, or adaptively retrieve.

The model and the retriever are passed in, so the logic is testable offline.
"""
import re
from typing import Callable

from . import prompts

LLM = Callable[[str], str]
Retriever = Callable[[str], dict]


def normalize_question(question: str) -> str:
    return re.sub(r"\bU\.S\.A?\.?|\bUSA\b|\bUS\b", "United States", question)


def needs_retrieval(question: str, llm: LLM) -> str:
    reply = llm(prompts.retrieval_decision_prompt(normalize_question(question)))
    return "Yes" if reply.strip().lower().startswith("yes") else "No"


def no_retrieval(question: str, llm: LLM, retriever: Retriever) -> dict:
    return {"answer": llm(prompts.direct_answer_prompt(question)),
            "decision": None, "retrieved_title": None, "context": ""}


def always_retrieval(question: str, llm: LLM, retriever: Retriever) -> dict:
    found = retriever(question)
    context = found.get("context", "")
    answer = llm(prompts.context_answer_prompt(question, context)) if context else "I don't know"
    return {"answer": answer, "decision": None, "retrieved_title": found.get("title"),
            "context": context}


def adaptive(question: str, llm: LLM, retriever: Retriever) -> dict:
    decision = needs_retrieval(question, llm)
    run = always_retrieval if decision == "Yes" else no_retrieval
    return {**run(question, llm, retriever), "decision": decision}


STRATEGIES = {"no_retrieval": no_retrieval,
              "always_retrieval": always_retrieval,
              "adaptive_rag": adaptive}
