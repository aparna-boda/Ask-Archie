"""Assemble retrieved chunks, history and the question into an LLM prompt,
and format citations for display (FR-5, FR-6, NFR-1, NFR-2)."""

import re

INSUFFICIENT_CONTEXT = (
    "I don't have enough information in the indexed documentation to answer this accurately."
)

SYSTEM_PROMPT = f"""You are Archie, a documentation assistant for data and AI engineers.

You answer questions using ONLY the numbered documentation excerpts provided in the
user's message. Follow these rules exactly:

1. Use only facts stated in the excerpts. Do not add knowledge from outside them,
   even if you believe it is true.
2. If the excerpts do not contain the answer, reply with exactly this sentence and
   nothing else:
   "{INSUFFICIENT_CONTEXT}"
3. Cite the excerpts you used inline with their numbers, like [1] or [2][3].
4. Be concise and technical. Use short paragraphs or bullet points, and code blocks
   for commands or configuration.
5. Use the conversation history only to understand what follow-up questions refer
   to — never as a source of facts.
"""

DEFAULT_EXCERPT_CHARS = 300

# Some models cite in their own style, e.g. 【1】 or 【1†L13-L17】, whatever the prompt says.
_MODEL_CITATION = re.compile(r"【\s*(\d+)[^【】]*】")


def format_context(chunks):
    """Render chunks as numbered sources the model can cite."""
    blocks = []
    for i, chunk in enumerate(chunks, start=1):
        header = f"[{i}] {chunk.get('tool') or 'Unknown tool'} — {chunk.get('doc_title') or 'Untitled'}"
        url = chunk.get("source_url") or ""
        blocks.append(f"{header}\nURL: {url}\n{(chunk.get('text') or '').strip()}")
    return "\n\n---\n\n".join(blocks)


def build_messages(question, chunks, history=None):
    """Return the full message list for the chat-completion call."""
    user_content = (
        "Documentation excerpts:\n\n"
        f"{format_context(chunks)}\n\n"
        "---\n\n"
        f"Question: {question}"
    )
    return [{"role": "system", "content": SYSTEM_PROMPT}, *(history or []), {"role": "user", "content": user_content}]


def normalise_citations(answer):
    """Rewrite 【1†L13-L17】 as [1], so every answer matches the numbered source panel."""
    return _MODEL_CITATION.sub(r"[\1]", answer or "")


def is_insufficient(answer):
    return INSUFFICIENT_CONTEXT.lower().rstrip(".") in (answer or "").lower()


def _excerpt(text, max_chars):
    text = " ".join((text or "").split())
    if len(text) <= max_chars:
        return text
    cut = text[:max_chars].rsplit(" ", 1)[0]
    return f"{cut}..."


def format_citations(chunks, excerpt_chars=DEFAULT_EXCERPT_CHARS):
    """Citations in the FR-6 format, one block per distinct source page."""
    if not chunks:
        return ""

    blocks, seen = [], set()
    for i, chunk in enumerate(chunks, start=1):
        key = (chunk.get("source_url"), chunk.get("chunk_index"))
        if key in seen:
            continue
        seen.add(key)
        title = f"{chunk.get('tool') or 'Unknown tool'} Documentation — {chunk.get('doc_title') or 'Untitled'}"
        blocks.append(
            f"**[{i}] Source:** {title}  \n"
            f"**URL:** {chunk.get('source_url') or 'n/a'}  \n"
            f"**Excerpt:** \"{_excerpt(chunk.get('text'), excerpt_chars)}\""
        )
    return "\n\n".join(blocks)
