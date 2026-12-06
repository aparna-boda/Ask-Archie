"""Smoke tests for the Gradio app: it builds, and the callbacks behave."""

import app
from chat.context_builder import INSUFFICIENT_CONTEXT
from chat.engine import ArchieAnswer
from chat.llm import LLMError


def test_demo_builds():
    assert app.demo is not None


def test_corpus_coverage_lists_every_category():
    md = app.corpus_coverage_markdown()
    for category in ["DE Core", "AI / ML", "AWS", "GCP", "Anthropic"]:
        assert f"**{category}**" in md
    assert "46 tools" in md


def test_respond_appends_messages_and_citations(monkeypatch):
    monkeypatch.setattr(app, "answer_question", lambda q, m, c: ArchieAnswer("answer [1]", "**[1] Source:** x", 1))
    textbox, history, citations, memory = app.respond("question?", [], app.new_memory())
    assert textbox == ""
    assert history == [{"role": "user", "content": "question?"}, {"role": "assistant", "content": "answer [1]"}]
    assert "Source" in citations


def test_respond_shows_friendly_error(monkeypatch):
    def boom(q, m, c):
        raise LLMError("GROQ_API_KEY is not set")

    monkeypatch.setattr(app, "answer_question", boom)
    _, history, citations, _ = app.respond("question?", [], app.new_memory())
    assert history[-1]["content"].startswith("⚠️ GROQ_API_KEY")
    assert "No sources" in citations


def test_refusal_has_no_citations(monkeypatch):
    monkeypatch.setattr(app, "answer_question", lambda q, m, c: ArchieAnswer(INSUFFICIENT_CONTEXT, "", 0))
    _, _, citations, _ = app.respond("unknown?", [], app.new_memory())
    assert "No sources" in citations


def test_clear_resets_everything():
    history, citations, memory = app.clear_conversation()
    assert history == [] and len(memory) == 0
