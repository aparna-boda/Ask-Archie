"""Groq chat-completion call (FR-5)."""

import logging
import os
from functools import lru_cache

from dotenv import load_dotenv

logger = logging.getLogger("chat.llm")


class LLMError(RuntimeError):
    """Raised when the LLM call fails, with a message safe to show users."""


@lru_cache(maxsize=1)
def get_groq_client():
    from groq import Groq

    load_dotenv()
    api_key = os.getenv("GROQ_API_KEY")
    if not api_key:
        raise LLMError("GROQ_API_KEY is not set (in .env locally, or as a Space secret).")
    return Groq(api_key=api_key)


def generate(messages, config=None, client=None):
    """Send `messages` to Groq and return the answer text."""
    llm_cfg = (config or {}).get("llm", {})
    model = llm_cfg.get("model", "openai/gpt-oss-120b")

    options = {}
    if llm_cfg.get("reasoning_effort"):  # models that don't reason may reject this
        options["reasoning_effort"] = llm_cfg["reasoning_effort"]

    client = client or get_groq_client()
    try:
        response = client.chat.completions.create(
            model=model,
            messages=messages,
            max_completion_tokens=llm_cfg.get("max_tokens", 4096),
            temperature=llm_cfg.get("temperature", 0.1),
            **options,
        )
    except Exception as exc:  # network, auth, rate limit, decommissioned model...
        logger.exception("Groq call failed | model=%s", model)
        raise LLMError(f"The language model request failed ({type(exc).__name__}). Please try again.") from exc

    answer = (response.choices[0].message.content or "").strip()
    if not answer:
        # A reasoning model can spend its whole token budget before it answers.
        # Without this check, the UI would show a blank answer with sources beside it.
        logger.error("Groq returned no answer text | model=%s", model)
        raise LLMError("The language model returned an empty answer. Please try again.")
    logger.info("generate | model=%s | answer_chars=%d", model, len(answer))
    return answer
