"""Groq chat-completion wrapper."""
import os
import time

from dotenv import load_dotenv

load_dotenv()

DEFAULT_MODEL = "openai/gpt-oss-20b"


def call_llm(prompt: str, retries: int = 3) -> str:
    """Send one prompt to Groq; the model can be changed with GROQ_MODEL."""
    from groq import Groq

    key = os.getenv("GROQ_API_KEY")
    if not key:
        raise EnvironmentError("GROQ_API_KEY is missing (environment or .env file).")
    client = Groq(api_key=key)
    model = os.getenv("GROQ_MODEL", DEFAULT_MODEL)
    # gpt-oss models spend tokens on reasoning before answering
    extra = {"reasoning_effort": "low"} if "gpt-oss" in model else {}

    for attempt in range(retries):
        try:
            response = client.chat.completions.create(
                model=model,
                messages=[{"role": "user", "content": prompt}],
                temperature=0,
                max_completion_tokens=1024,
                **extra,
            )
            return (response.choices[0].message.content or "").strip()
        except Exception as error:
            if attempt == retries - 1:
                raise RuntimeError(f"Groq request failed after {retries} attempts: {error}") from error
            time.sleep(2 ** (attempt + 1))
