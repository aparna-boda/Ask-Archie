"""The local index and the terminal command, using a real Qdrant folder and fake models."""

import pytest
from qdrant_client import QdrantClient

import ask
import store
from chat.engine import ArchieAnswer
from chat.llm import LLMError
from chat.memory import ConversationMemory
from ingestion import indexer
from retrieval.searcher import load_config, search

CHUNK = {
    "tool": "Apache Kafka", "category": "DE Core", "source_url": "https://e.com/ops",
    "doc_title": "Operations", "chunk_index": 0, "text": "Partitions can't be reduced.",
}
VECTOR = [1.0] + [0.0] * 1023


@pytest.fixture
def local(tmp_path, monkeypatch):
    monkeypatch.setattr(store, "LOCAL_INDEX", tmp_path / "index")
    monkeypatch.setattr(store, "load_dotenv", lambda: None)
    for name in ("QDRANT_URL", "QDRANT_API_KEY"):
        monkeypatch.delenv(name, raising=False)
    store.get_qdrant_client.cache_clear()
    yield
    if store.get_qdrant_client.cache_info().currsize:
        store.get_qdrant_client().close()
    store.get_qdrant_client.cache_clear()


def test_index_is_kept_in_the_folder_and_found_again(local):
    indexer.index_chunks([(VECTOR, CHUNK)])
    store.get_qdrant_client().close()
    store.get_qdrant_client.cache_clear()  # as if the program had been restarted

    found = search("q", load_config(), embed_fn=lambda q: VECTOR)
    assert [chunk["source_url"] for chunk in found] == ["https://e.com/ops"]
    assert search("q", load_config(), embed_fn=lambda q: VECTOR, tool="Apache Spark") == []


def test_searching_before_building_the_index_says_what_to_do(local):
    with pytest.raises(RuntimeError, match="python ingest.py"):
        search("q", load_config(), embed_fn=lambda q: VECTOR)


def test_a_folder_in_use_gives_a_clear_message(local):
    other = QdrantClient(path=str(store.LOCAL_INDEX))
    try:
        with pytest.raises(RuntimeError, match="already open"):
            store.get_qdrant_client()
    finally:
        other.close()


def test_half_a_cloud_setup_is_an_error(local, monkeypatch):
    monkeypatch.setenv("QDRANT_URL", "https://example.com")
    with pytest.raises(RuntimeError, match="both"):
        store.get_qdrant_client()


def test_terminal_prints_the_answer_and_only_the_cited_sources(monkeypatch, capsys):
    chunks = [CHUNK, dict(CHUNK, source_url="https://e.com/unused")]
    monkeypatch.setattr(ask, "answer_question", lambda q, m, c: ArchieAnswer("No [1].", "", 2, chunks))
    assert ask.main(["Can", "I?"]) == 0
    out = capsys.readouterr().out
    assert "No [1]." in out and "https://e.com/ops" in out
    assert "unused" not in out


def test_terminal_reports_errors(monkeypatch, capsys):
    def fail(question, memory, config):
        raise LLMError("no key")

    monkeypatch.setattr(ask, "answer_question", fail)
    assert ask.main(["Q?"]) == 1
    assert "no key" in capsys.readouterr().err


def test_terminal_conversation_keeps_its_memory(monkeypatch, capsys):
    seen = []

    def remember(question, memory, config):
        seen.append((question, memory.last_user_message()))
        memory.add(question, "A")
        return ArchieAnswer("A", "", 0)

    replies = iter(["first", "", "second", "exit"])
    monkeypatch.setattr(ask, "answer_question", remember)
    monkeypatch.setattr("builtins.input", lambda prompt: next(replies))
    assert ask.main([]) == 0
    assert seen == [("first", None), ("second", "first")]
