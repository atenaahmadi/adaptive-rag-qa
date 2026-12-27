# Adaptive RAG for Short-form Open-Domain QA

Deciding **when** to retrieve: a small course implementation (NLP) inspired by
[RetrievalQA](https://aclanthology.org/2024.findings-acl.415) (Zhang, Fang and Chen, Findings of ACL 2024)
and its Time-Aware Adaptive Retrieval (TA-ARE) prompt.

| Strategy | Behaviour |
|---|---|
| `no_retrieval` | answers from the model's own knowledge |
| `always_retrieval` | searches the web (Tavily), then answers from the context |
| `adaptive_rag` | asks the model whether retrieval is needed, then picks a route |

## Quick start

```bash
pip install -e ".[dev]"
pytest -q                 # offline, no API keys needed
cp .env.example .env      # add your Groq and Tavily keys
adaptive-rag              # evaluate on data/dataset.json
adaptive-rag --question "Who is the current president of Argentina?"
```

## Dataset and evaluation

[`data/dataset.json`](data/dataset.json): 30 NLP questions, split between stable textbook concepts
(no retrieval needed) and specific facts such as ACL 2024/2025 award papers (retrieval needed).

- **Answer accuracy:** the language model judges whether the prediction is equivalent to a reference answer.
  Each verdict is saved next to the prediction for manual checking.
- **Routing accuracy:** the adaptive decision compared with the dataset label.
- **Average context tokens:** the cost of retrieval for each strategy.

This setup has not been benchmarked yet.

## Pilot run

An earlier version on 12 other questions ([dataset](data/pilot_dataset.json), [raw results](results/original_run.csv)),
with `llama-3.1-8b-instant` (since retired by Groq; the default is now `openai/gpt-oss-20b`) and string matching:

| Strategy | Answer accuracy | Routing accuracy |
|---|---:|---:|
| No retrieval | 41.7% | |
| Always retrieval | 50.0% | |
| Adaptive | 50.0% | 83.3% |

**These numbers are not evidence of generalization:** 8 of the 12 questions appeared, identically or nearly so,
among the few-shot examples, and a hand-written rule forced "No" for the five common-knowledge questions.
The current code removes both.

In that run retrieval could also make things worse: search snippets led the model to name the wrong
CEO of OpenAI and an old Best Picture winner.

## Limitations

- 30 questions are too few for firm conclusions; the full RetrievalQA benchmark has 1,271.
- The judge is the same model that answers, so its verdicts should be spot-checked.
- Some award questions share words with the expected paper title, which makes them easier.
- Reference answers to time-sensitive questions need maintenance.
