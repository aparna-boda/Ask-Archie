"""Ask Archie from the terminal.

    python ask.py "Can I reduce the number of partitions of a Kafka topic?"
    python ask.py            # start a conversation; follow-up questions work
"""

import logging
import os
import re
import sys

os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")

from chat.engine import answer_question  # noqa: E402
from chat.llm import LLMError  # noqa: E402
from chat.memory import ConversationMemory  # noqa: E402
from retrieval.searcher import load_config  # noqa: E402


def cited_sources(answer, chunks):
    """List only the sources the answer cites, one line per [n]."""
    cited = {int(n) for group in re.findall(r"\[(\d+(?:\s*,\s*\d+)*)\]", answer) for n in group.split(",")}
    return [
        f"[{i}] {chunk.get('doc_title') or 'Untitled'}\n    {chunk.get('source_url') or ''}"
        for i, chunk in enumerate(chunks, start=1)
        if i in cited
    ]


def ask(question, memory, config):
    """Print the answer and its sources. Return False if something went wrong."""
    print("Searching the docs...", file=sys.stderr)
    try:
        result = answer_question(question, memory, config)
    except (LLMError, RuntimeError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return False
    print(f"\n{result.answer}")
    sources = cited_sources(result.answer, result.chunks)
    if sources:
        print("\nSources:\n" + "\n".join(sources))
    print()
    return True


def main(args):
    logging.disable(logging.CRITICAL)  # keep the terminal for the answer
    config = load_config()
    memory = ConversationMemory(max_history=config.get("memory", {}).get("max_history", 10))
    if args:
        return 0 if ask(" ".join(args), memory, config) else 1

    print("Ask Archie. Type a question, or 'exit' to stop.")
    while True:
        try:
            question = input("> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            return 0
        if question.lower() in {"exit", "quit"}:
            return 0
        if question:
            ask(question, memory, config)


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
