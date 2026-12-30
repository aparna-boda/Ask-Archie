"""Offline tests for the query pipeline.

Qdrant, the cross-encoder and Groq are replaced with small fakes, so these run
in seconds with no models, keys or network — and exercise our logic: payload
mapping, reranking order, prompt grounding, refusals, citations and memory.
"""

from types import SimpleNamespace

import pytest

from chat.context_builder import (
    INSUFFICIENT_CONTEXT,
    SYSTEM_PROMPT,
    build_messages,
    format_citations,
    is_insufficient,
    normalise_citations,
)
from chat.engine import answer_question, build_retrieval_query
from chat.llm import LLMError, generate
from chat.memory import ConversationMemory
from retrieval.reranker import rerank
from retrieval.searcher import search
from retrieval.tools import tools_named_in

CONFIG = {
    "retrieval": {"initial_top_k": 20, "reranked_top_k": 2, "similarity_threshold": 0.5},
    "qdrant": {"collection_name": "archie-docs"},
    "llm": {"model": "test-model", "max_tokens": 256, "temperature": 0.1},
}

KAFKA = {
    "text": "Consumer group rebalancing reassigns partitions when a member joins or leaves the group.",
    "tool": "Apache Kafka", "category": "DE Core",
    "source_url": "https://kafka.apache.org/documentation/#consumergroup",
    "doc_title": "Consumer Groups", "chunk_index": 4,
}
SPARK = {
    "text": "spark.executor.memory sets the amount of memory to use per executor process.",
    "tool": "Apache Spark", "category": "DE Core",
    "source_url": "https://spark.apache.org/docs/latest/configuration.html",
    "doc_title": "Configuration", "chunk_index": 12,
}
AIRFLOW = {
    "text": "The scheduler monitors all tasks and DAGs, then triggers task instances.",
    "tool": "Apache Airflow", "category": "DE Core",
    "source_url": "https://airflow.apache.org/docs/scheduler.html",
    "doc_title": "Scheduler", "chunk_index": 0,
}


# ---------- Searcher ----------

class FakeQdrant:
    def __init__(self, points):
        self.points, self.calls = points, []

    def collection_exists(self, name):
        return True

    def query_points(self, **kwargs):
        self.calls.append(kwargs)
        return SimpleNamespace(points=self.points)


def test_search_maps_payload_and_passes_config():
    client = FakeQdrant([SimpleNamespace(score=0.83, payload=KAFKA)])
    results = search("rebalancing", CONFIG, client=client, embed_fn=lambda q: [0.1, 0.2])

    assert results == [dict(KAFKA, score=0.83)]
    call = client.calls[0]
    assert call["collection_name"] == "archie-docs"
    assert call["limit"] == 20
    assert call["score_threshold"] == 0.5
    assert call["query"] == [0.1, 0.2]


def test_search_tolerates_missing_payload_fields():
    client = FakeQdrant([SimpleNamespace(score=0.7, payload={"text": "only text"})])
    result = search("q", CONFIG, client=client, embed_fn=lambda q: [0.0])[0]
    assert result["text"] == "only text" and result["tool"] is None


def test_search_can_be_limited_to_one_tool():
    client = FakeQdrant([])
    search("q", CONFIG, client=client, embed_fn=lambda q: [0.0], tool="Apache Kafka")
    condition = client.calls[0]["query_filter"].must[0]
    assert (condition.key, condition.match.value) == ("tool", "Apache Kafka")

    search("q", CONFIG, client=client, embed_fn=lambda q: [0.0])
    assert client.calls[1]["query_filter"] is None


@pytest.mark.parametrize(("question", "expected"), [
    ("Expire Iceberg snapshots, then add kafka partitions?", ["Apache Iceberg", "Apache Kafka"]),
    ("Load S3 files into Redshift", ["Amazon S3", "Amazon Redshift"]),
    ("Is my array an x-ray?", []),  # not the Ray library
    ("What is a partition?", []),
])
def test_tools_named_in_question(question, expected):
    assert tools_named_in(question) == expected


# ---------- Reranker ----------

class FakeCrossEncoder:
    """Scores a chunk by how many query words it contains."""

    def predict(self, pairs):
        return [sum(w in text.lower() for w in query.lower().split()) for query, text in pairs]


def test_rerank_orders_by_score_and_truncates():
    ranked = rerank("executor memory", [KAFKA, SPARK, AIRFLOW], CONFIG, model=FakeCrossEncoder())
    assert len(ranked) == 2
    assert ranked[0]["tool"] == "Apache Spark"
    assert ranked[0]["rerank_score"] >= ranked[1]["rerank_score"]


def test_rerank_empty_input():
    assert rerank("anything", [], CONFIG, model=FakeCrossEncoder()) == []


# ---------- Context builder ----------

def test_prompt_contains_numbered_sources_history_and_question():
    history = [{"role": "user", "content": "earlier"}, {"role": "assistant", "content": "reply"}]
    messages = build_messages("What triggers it?", [KAFKA, SPARK], history)

    assert messages[0] == {"role": "system", "content": SYSTEM_PROMPT}
    assert messages[1:3] == history
    final = messages[-1]["content"]
    assert "[1] Apache Kafka — Consumer Groups" in final
    assert "[2] Apache Spark — Configuration" in final
    assert final.rstrip().endswith("Question: What triggers it?")


def test_system_prompt_enforces_grounding():
    assert "ONLY" in SYSTEM_PROMPT
    assert INSUFFICIENT_CONTEXT in SYSTEM_PROMPT


def test_citations_follow_required_format():
    md = format_citations([KAFKA])
    assert "Source:** Apache Kafka Documentation — Consumer Groups" in md
    assert "URL:** https://kafka.apache.org/documentation/#consumergroup" in md
    assert "Excerpt:** \"Consumer group rebalancing" in md


def test_citation_excerpts_are_truncated_and_deduplicated():
    long_chunk = dict(KAFKA, text="word " * 500)
    md = format_citations([long_chunk, long_chunk], excerpt_chars=50)
    assert md.count("Source:") == 1
    assert "..." in md


def test_insufficient_detection_is_lenient():
    assert is_insufficient(INSUFFICIENT_CONTEXT)
    assert is_insufficient("  " + INSUFFICIENT_CONTEXT.rstrip(".").upper())
    assert not is_insufficient("Rebalancing happens when a consumer joins [1].")


@pytest.mark.parametrize(("raw", "expected"), [
    ("Yes【1】.", "Yes[1]."),
    ("Yes【1†L13-L17】.", "Yes[1]."),
    ("Both【1】【3†source】.", "Both[1][3]."),
    ("Already fine [2].", "Already fine [2]."),
    ("【note】 is not a citation.", "【note】 is not a citation."),
])
def test_model_style_citations_become_plain_numbers(raw, expected):
    assert normalise_citations(raw) == expected


# ---------- Memory ----------

def test_memory_keeps_only_recent_exchanges():
    memory = ConversationMemory(max_history=2)
    for i in range(5):
        memory.add(f"q{i}", f"a{i}")
    assert len(memory) == 2
    assert memory.as_messages()[0] == {"role": "user", "content": "q3"}
    assert memory.last_user_message() == "q4"
    memory.clear()
    assert memory.as_messages() == []


def test_follow_up_retrieval_query_includes_previous_question():
    memory = ConversationMemory()
    assert build_retrieval_query("How does Kafka rebalance?", memory) == "How does Kafka rebalance?"
    memory.add("How does Kafka rebalance?", "It reassigns partitions [1].")
    assert build_retrieval_query("What triggers it?", memory) == "How does Kafka rebalance? What triggers it?"


# ---------- Engine (end to end with fakes) ----------

class Recorder:
    def __init__(self, reply):
        self.reply, self.calls = reply, []

    def __call__(self, messages, config):
        self.calls.append(messages)
        return self.reply


def test_answer_with_citations():
    llm = Recorder("Rebalancing reassigns partitions when membership changes [1].")
    memory = ConversationMemory()
    result = answer_question(
        "How does Kafka rebalance?", memory, CONFIG,
        search_fn=lambda q, c: [KAFKA, SPARK],
        rerank_fn=lambda q, cands, c: cands[:1],
        generate_fn=llm,
    )
    assert result.sources_used == 1
    assert "consumergroup" in result.citations
    assert "Consumer group rebalancing" in llm.calls[0][-1]["content"]
    assert len(memory) == 1


def test_engine_fixes_citations_and_returns_the_chunks():
    memory = ConversationMemory()
    result = answer_question(
        "How does Kafka rebalance?", memory, CONFIG,
        search_fn=lambda q, c: [KAFKA], rerank_fn=lambda q, cands, c: cands,
        generate_fn=Recorder("It reassigns partitions【1†L1-L2】."),
    )
    assert result.answer == "It reassigns partitions[1]."
    assert memory.as_messages()[-1]["content"] == result.answer
    assert result.chunks == [KAFKA]


def search_by_tool(chunks, calls=None):
    """Fake search over `chunks` that honours the tool filter."""
    def fake(query, config, tool=None):
        if calls is not None:
            calls.append(tool)
        return [c for c in chunks if tool in (None, c["tool"])]
    return fake


def ask(question, chunks, calls=None):
    return answer_question(
        question, ConversationMemory(), CONFIG, search_fn=search_by_tool(chunks, calls),
        rerank_fn=lambda q, cands, c: cands[:c["retrieval"]["reranked_top_k"]],
        generate_fn=Recorder("Yes [1]."),
    )


def test_every_named_tool_gets_a_place():
    # Two Kafka chunks would fill both places if there were only one search.
    result = ask("Do Kafka and Spark both rebalance?", [KAFKA, dict(KAFKA, chunk_index=5), SPARK])
    assert [c["tool"] for c in result.chunks] == ["Apache Kafka", "Apache Spark"]


def test_one_named_tool_searches_everything():
    calls = []
    ask("How does Kafka rebalance?", [KAFKA], calls)
    assert calls == [None]


def test_falls_back_when_only_one_named_tool_has_results():
    calls = []
    result = ask("Kafka to PostgreSQL: is it exactly-once?", [KAFKA, AIRFLOW], calls)
    assert calls == ["Apache Kafka", "PostgreSQL", None]
    assert len(result.chunks) == 2  # the normal search, not just Kafka


def test_no_candidates_refuses_without_calling_llm():
    llm = Recorder("should not be used")
    result = answer_question(
        "What is the airspeed of a swallow?", ConversationMemory(), CONFIG,
        search_fn=lambda q, c: [], rerank_fn=lambda q, cands, c: cands, generate_fn=llm,
    )
    assert result.answer == INSUFFICIENT_CONTEXT
    assert result.citations == ""
    assert llm.calls == []


def test_model_refusal_shows_no_citations():
    result = answer_question(
        "Something the chunks don't cover", ConversationMemory(), CONFIG,
        search_fn=lambda q, c: [AIRFLOW], rerank_fn=lambda q, cands, c: cands,
        generate_fn=Recorder(INSUFFICIENT_CONTEXT),
    )
    assert result.citations == "" and result.sources_used == 0


def test_follow_up_passes_history_to_llm():
    llm = Recorder("It is triggered by a member joining or leaving [1].")
    memory = ConversationMemory()
    memory.add("How does Kafka rebalance?", "It reassigns partitions [1].")
    seen_queries = []

    def fake_search(query, config):
        seen_queries.append(query)
        return [KAFKA]

    answer_question("What triggers it?", memory, CONFIG, search_fn=fake_search,
                    rerank_fn=lambda q, cands, c: cands, generate_fn=llm)

    assert "How does Kafka rebalance?" in seen_queries[0]
    roles = [m["role"] for m in llm.calls[0]]
    assert roles == ["system", "user", "assistant", "user"]


def test_blank_question_short_circuits():
    result = answer_question("   ", ConversationMemory(), CONFIG,
                             search_fn=pytest.fail, rerank_fn=pytest.fail, generate_fn=pytest.fail)
    assert result.sources_used == 0


# ---------- LLM client ----------

class FakeGroq:
    def __init__(self, content=None, error=None):
        self.kwargs, self.error, self.content = None, error, content
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    def _create(self, **kwargs):
        self.kwargs = kwargs
        if self.error:
            raise self.error
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=self.content))])


def test_generate_uses_config_and_strips_output():
    client = FakeGroq(content="  answer [1]  ")
    assert generate([{"role": "user", "content": "q"}], CONFIG, client=client) == "answer [1]"
    assert client.kwargs["model"] == "test-model"
    assert client.kwargs["temperature"] == 0.1


def test_generate_wraps_failures_in_friendly_error():
    with pytest.raises(LLMError, match="request failed"):
        generate([], CONFIG, client=FakeGroq(error=ConnectionError("boom")))


def test_generate_sends_reasoning_effort_only_when_configured():
    messages = [{"role": "user", "content": "q"}]
    client = FakeGroq(content="answer")
    generate(messages, CONFIG, client=client)
    assert "reasoning_effort" not in client.kwargs
    assert client.kwargs["max_completion_tokens"] == 256

    generate(messages, {"llm": {**CONFIG["llm"], "reasoning_effort": "low"}}, client=client)
    assert client.kwargs["reasoning_effort"] == "low"


@pytest.mark.parametrize("content", [None, "   "])
def test_empty_answer_is_an_error_not_a_blank_reply(content):
    with pytest.raises(LLMError, match="empty answer"):
        generate([], CONFIG, client=FakeGroq(content=content))
