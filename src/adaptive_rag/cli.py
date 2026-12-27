"""Command line entry point."""
import argparse
import sys
from pathlib import Path

from .evaluation import evaluate, load_dataset
from .llm import call_llm
from .pipeline import adaptive
from .retrieval import retrieve_web_context


def main() -> None:
    parser = argparse.ArgumentParser(description="Adaptive RAG with Groq and Tavily.")
    parser.add_argument("--question", help="answer one question instead of evaluating")
    parser.add_argument("--dataset", type=Path, default=Path("data/dataset.json"))
    parser.add_argument("--output", type=Path, default=Path("results/latest.csv"))
    args = parser.parse_args()
    try:
        if args.question:
            result = adaptive(args.question, call_llm, retrieve_web_context)
            print(f"Retrieval: {result['decision']}\nSource: {result['retrieved_title']}\n"
                  f"Answer: {result['answer']}")
            return
        summary, detailed = evaluate(load_dataset(args.dataset), call_llm, retrieve_web_context)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        detailed.to_csv(args.output, index=False)
        print(summary.to_string(index=False))
    except (OSError, RuntimeError) as error:
        sys.exit(f"Error: {error}")


if __name__ == "__main__":
    main()
