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

## Course results

Reported for the final course version on these 30 questions: `llama-3.1-8b-instant`, Tavily search, LLM judge.

| Strategy | Answer accuracy | Avg. context tokens | Routing accuracy |
|---|---:|---:|---:|
| No retrieval | 46.7% | 0 | |
| Always retrieval | 83.3% | 275.2 | |
| Adaptive | 86.7% | 177.4 | 86.7% |

Adaptive retrieval sent about 36% less context than always retrieving, at a similar accuracy.

How to read these numbers:

- That version had a hand-written rule forcing "No" for 4 of the questions, which helps both routing accuracy
  and token savings. The current code removes it.
- The gap between 86.7% and 83.3% is a single question, so it does not show that adaptive retrieval is more accurate.
- The reference answer for the publication date was wrong at the time (corrected since).
- Groq has since retired that model. The current code (default `openai/gpt-oss-20b`) has not been benchmarked,
  and the raw outputs of this run are not included.

An earlier 12-question pilot is kept in [`data/pilot_dataset.json`](data/pilot_dataset.json) and
[`results/original_run.csv`](results/original_run.csv). In it, search snippets sometimes made answers worse
(wrong CEO of OpenAI, an old Best Picture winner).

## Limitations

- 30 questions are too few for firm conclusions; the full RetrievalQA benchmark has 1,271.
- The judge is the same model that answers, so its verdicts should be spot-checked.
- Some award questions share words with the expected paper title, which makes them easier.
- Reference answers to time-sensitive questions need maintenance.
