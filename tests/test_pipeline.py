from pathlib import Path

from adaptive_rag import pipeline, prompts
from adaptive_rag.evaluation import evaluate, judge_answer, load_dataset, normalize

DATA = Path(__file__).parents[1] / "data"
DATASET = load_dataset(DATA / "dataset.json")


def fake_llm(prompt):
    if "Only answer Yes or No" in prompt:
        return "Yes" if "current" in prompt.rsplit("Question:", 1)[1] else "No"
    return "Paris"


def fake_retriever(question):
    return {"title": "stub", "context": "stub context"}


def test_few_shot_examples_do_not_leak_evaluation_questions():
    examples = {normalize(q) for q, _ in prompts.FEW_SHOT}
    assert not examples & {normalize(item["question"]) for item in DATASET + load_dataset(DATA / "pilot_dataset.json")}


def test_adaptive_routes_on_decision():
    used = pipeline.adaptive("Who is the current CEO?", fake_llm, fake_retriever)
    skipped = pipeline.adaptive("What is the capital of France?", fake_llm, fake_retriever)
    assert (used["decision"], used["retrieved_title"]) == ("Yes", "stub")
    assert (skipped["decision"], skipped["retrieved_title"]) == ("No", None)


def test_judge_parses_the_model_verdict():
    assert judge_answer(["Q1"], "Q1.", lambda p: "True") == (True, "True")
    assert judge_answer(["Q1"], "Q2", lambda p: "False")[0] is False
    assert judge_answer(["Q1"], "  ", lambda p: "True") == (False, "")


def test_evaluate_reports_all_strategies():
    summary, detailed = evaluate(DATASET, fake_llm, fake_retriever)
    assert len(detailed) == 3 * len(DATASET)
    assert (summary["scored_questions"] == len(DATASET)).all()
    assert detailed.groupby("method")["context_tokens"].sum()["no_retrieval"] == 0
