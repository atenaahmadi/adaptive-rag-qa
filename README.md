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

## Original run

Recorded with `llama-3.1-8b-instant` on 12 questions ([raw results](results/original_run.csv)):

| Strategy | Answer accuracy | Routing accuracy |
|---|---:|---:|
| No retrieval | 41.7% | |
| Always retrieval | 50.0% | |
| Adaptive | 50.0% | 83.3% |

**Read these numbers with caution.** They come from an earlier version of the code:

- 8 of the 12 evaluation questions appeared, identically or nearly so, among the few-shot examples.
- A hand-written rule forced "No" for the five common-knowledge questions.
- The matcher rejected `H₂O` for `H2O`, and some reference answers were already out of date.

So the routing accuracy is **not** evidence of generalization. The current code removes the leaking
examples and the rule, fixes the matcher and updates the reference answers (as of December 2026).
Groq has since retired that model, so the default is now `openai/gpt-oss-20b`.
The new setup has not been benchmarked yet.

## Observed failure mode

Retrieval can make things worse: in the original run, search snippets led the model to name the
wrong CEO of OpenAI and an old Best Picture winner.

## Limitations

- 12 questions are far too few for conclusions; the full RetrievalQA benchmark has 1,271.
- Matching is string based.
- Answers to time-sensitive questions change, so reference answers need maintenance.
- One question refers to private information that web search cannot answer.
