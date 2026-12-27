from pathlib import Path

from adaptive_rag import pipeline, prompts
from adaptive_rag.evaluation import answer_matches, evaluate, load_dataset, normalize

DATASET = load_dataset(Path(__file__).parents[1] / "data" / "dataset.json")


def fake_llm(prompt):
    if "Only answer Yes or No" in prompt:
        return "Yes" if "current" in prompt.rsplit("Question:", 1)[1] else "No"
    return "Paris"


def fake_retriever(question):
    return {"title": "stub", "context": "stub context"}


def test_few_shot_examples_do_not_leak_evaluation_questions():
    examples = {normalize(q) for q, _ in prompts.FEW_SHOT}
    assert not examples & {normalize(item["question"]) for item in DATASET}


def test_adaptive_routes_on_decision():
    used = pipeline.adaptive("Who is the current CEO?", fake_llm, fake_retriever)
    skipped = pipeline.adaptive("What is the capital of France?", fake_llm, fake_retriever)
    assert (used["decision"], used["retrieved_title"]) == ("Yes", "stub")
    assert (skipped["decision"], skipped["retrieved_title"]) == ("No", None)


def test_answer_matching():
    assert answer_matches(["H2O"], "H₂O.")
    assert not answer_matches(["Mars"], "Marshall")
    assert not answer_matches(["Washington"], "I don't know")


def test_evaluate_skips_unscorable_questions():
    summary, detailed = evaluate(DATASET, fake_llm, fake_retriever)
    assert len(detailed) == 3 * len(DATASET)
    assert (summary["scored_questions"] == len(DATASET) - 1).all()
