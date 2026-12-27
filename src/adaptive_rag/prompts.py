"""Prompt builders.

The few-shot examples must not appear in the evaluation set (enforced by a test).
"""
from datetime import date

FEW_SHOT = [
    ("What is the capital of Japan?", "No"),
    ("Who painted the Mona Lisa?", "No"),
    ("How many sides does a hexagon have?", "No"),
    ("In which year did the first Moon landing happen?", "No"),
    ("Who is the current Secretary-General of the United Nations?", "Yes"),
    ("Which team won the most recent FIFA World Cup?", "Yes"),
    ("What is the newest version of Python?", "Yes"),
    ("What did Daniel order at the cafe on 2023/05/04?", "Yes"),
]


def retrieval_decision_prompt(question: str, today: date | None = None) -> str:
    """TA-ARE-style prompt: today's date plus yes/no demonstrations."""
    today = today or date.today()
    examples = "\n\n".join(f"Question: {q}\nAnswer: {a}" for q, a in FEW_SHOT)
    return f"""Today is {today.isoformat()}.

Your task is to decide whether external retrieval is NECESSARY to answer a question correctly.

Answer Yes only if the question depends on recent/changing information, current events, latest/current status, obscure long-tail facts, or private/database-specific information.
Answer No if the question asks about stable common knowledge.

Only answer Yes or No.

Examples:

{examples}

Question: {question}
Answer:"""


def direct_answer_prompt(question: str) -> str:
    return f"""Answer the question using your own knowledge only.

If you do not know, say "I don't know".
Keep the answer short.

Question: {question}
Answer:"""


def context_answer_prompt(question: str, context: str) -> str:
    return f"""Answer the question using only the provided context.

If the context does not contain the answer, say "I don't know".
Keep the answer short.

Question: {question}
Context:
{context}

Answer:"""


def judge_prompt(accepted: list[str], predicted: str) -> str:
    return f"""You are evaluating short-answer question answering.

Decide whether the predicted answer is semantically equivalent to any of the gold answers.
Accept minor wording differences, abbreviations, and extra explanatory text if the core answer matches.
Return only True or False.

Gold answers: {" OR ".join(accepted)}
Predicted answer: {predicted}

Equivalent:"""
