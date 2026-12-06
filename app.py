"""Ask Archie — Gradio UI (FR-8).

Run locally with `python app.py`. On Hugging Face Spaces this file is the
entrypoint as-is; set GROQ_API_KEY, QDRANT_URL and QDRANT_API_KEY as secrets.
"""

import logging
from collections import defaultdict
from pathlib import Path

import gradio as gr
import yaml

from chat.engine import answer_question
from chat.llm import LLMError
from chat.memory import ConversationMemory

BASE_DIR = Path(__file__).resolve().parent
CONFIG_PATH = BASE_DIR / "config" / "config.yaml"
SOURCES_PATH = BASE_DIR / "corpus" / "sources.yaml"

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(name)s | %(message)s")

EXAMPLES = [
    "How does Kafka handle consumer group rebalancing?",
    "How do I size Spark executors for memory-heavy jobs?",
    "What's the difference between AWS Glue and EMR?",
    "What does the Claude API return when the context window is exceeded?",
]


def load_yaml(path):
    with open(path, "r") as f:
        return yaml.safe_load(f)


CONFIG = load_yaml(CONFIG_PATH)


def corpus_coverage_markdown(sources_path=SOURCES_PATH):
    """Markdown list of indexed tools grouped by category."""
    by_category = defaultdict(list)
    for source in load_yaml(sources_path).get("sources", []):
        by_category[source.get("category", "Other")].append(source.get("tool", "Unknown"))
    total = sum(len(tools) for tools in by_category.values())
    lines = [f"**{total} tools across {len(by_category)} categories**", ""]
    for category, tools in by_category.items():
        lines.append(f"- **{category}** ({len(tools)}): {', '.join(tools)}")
    return "\n".join(lines)


def new_memory():
    return ConversationMemory(max_history=CONFIG.get("memory", {}).get("max_history", 10))


def respond(message, chat_history, memory):
    """Gradio callback: returns cleared textbox, updated chat, citations, memory."""
    chat_history = list(chat_history or [])
    if not (message or "").strip():
        return "", chat_history, gr.update(), memory

    try:
        result = answer_question(message, memory, CONFIG)
        answer, citations = result.answer, result.citations
    except (LLMError, RuntimeError) as exc:
        answer, citations = f"⚠️ {exc}", ""

    chat_history += [
        {"role": "user", "content": message},
        {"role": "assistant", "content": answer},
    ]
    citations_md = citations or "_No sources cited for this answer._"
    return "", chat_history, citations_md, memory


def clear_conversation():
    return [], "_Citations for the latest answer will appear here._", new_memory()


def build_demo():
    with gr.Blocks(title="Ask Archie") as demo:
        gr.Markdown(
            "# 🤖 Ask Archie\n"
            "Answers from the **actual documentation** of a modern data & AI stack — with citations. "
            "If it's not in the docs, Archie says so."
        )
        memory = gr.State(new_memory)

        with gr.Row():
            with gr.Column(scale=3):
                chatbot = gr.Chatbot(label="Conversation", height=480)
                question = gr.Textbox(
                    placeholder="Ask about Spark, Kafka, Airflow, AWS, GCP, Claude…",
                    show_label=False,
                    autofocus=True,
                )
                with gr.Row():
                    ask = gr.Button("Ask", variant="primary")
                    clear = gr.Button("Clear conversation")
                gr.Examples(EXAMPLES, inputs=question)
            with gr.Column(scale=2):
                gr.Markdown("### 📚 Citations")
                citations = gr.Markdown("_Citations for the latest answer will appear here._")
                with gr.Accordion("Corpus coverage", open=False):
                    gr.Markdown(corpus_coverage_markdown())

        outputs = [question, chatbot, citations, memory]
        question.submit(respond, [question, chatbot, memory], outputs)
        ask.click(respond, [question, chatbot, memory], outputs)
        clear.click(clear_conversation, None, [chatbot, citations, memory])
        # The chatbot's own trash icon must reset memory too, or follow-ups would see stale history.
        chatbot.clear(clear_conversation, None, [chatbot, citations, memory])

    return demo


demo = build_demo()

if __name__ == "__main__":
    demo.launch()
