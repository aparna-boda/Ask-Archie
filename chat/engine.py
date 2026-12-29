"""Query pipeline orchestration: search -> rerank -> prompt -> LLM -> citations.

Kept separate from app.py so the full flow is testable without Gradio, and
every external dependency (vector search, reranker, LLM) is injectable.
"""

import logging
from dataclasses import dataclass, field

from chat.context_builder import (
    INSUFFICIENT_CONTEXT,
    build_messages,
    format_citations,
    is_insufficient,
    normalise_citations,
)
from chat.llm import generate
from retrieval.reranker import rerank
from retrieval.searcher import search

logger = logging.getLogger("chat.engine")


@dataclass
class ArchieAnswer:
    answer: str
    citations: str      # markdown; empty when nothing was cited
    sources_used: int
    chunks: list = field(default_factory=list)  # what the model was shown, for evaluation


def build_retrieval_query(question, memory):
    """Short follow-ups ("what triggers it?") retrieve poorly on their own, so
    the previous question is prepended to give the search the missing subject."""
    previous = memory.last_user_message() if memory is not None else None
    return f"{previous} {question}" if previous else question


def answer_question(question, memory, config, search_fn=search, rerank_fn=rerank, generate_fn=generate):
    question = (question or "").strip()
    if not question:
        return ArchieAnswer("Ask me something about the indexed documentation.", "", 0)

    candidates = search_fn(build_retrieval_query(question, memory), config)

    # NFR-2: nothing above the similarity threshold -> refuse without calling the LLM.
    if not candidates:
        logger.info("no candidates above threshold | question=%r", question)
        memory.add(question, INSUFFICIENT_CONTEXT)
        return ArchieAnswer(INSUFFICIENT_CONTEXT, "", 0)

    top_chunks = rerank_fn(question, candidates, config)
    messages = build_messages(question, top_chunks, memory.as_messages())
    answer = normalise_citations(generate_fn(messages, config))

    memory.add(question, answer)

    # A refusal cites nothing — showing sources would imply they support an answer.
    if is_insufficient(answer):
        return ArchieAnswer(answer, "", 0, top_chunks)

    return ArchieAnswer(answer, format_citations(top_chunks), len(top_chunks), top_chunks)
