---
title: Ask Archie
emoji: 🤖
colorFrom: blue
colorTo: indigo
sdk: gradio
sdk_version: 6.24.0
app_file: app.py
pinned: false
license: mit
---

# 🤖 Ask Archie

[![tests](https://github.com/aparna-boda/Ask-Archie/actions/workflows/tests.yml/badge.svg)](https://github.com/aparna-boda/Ask-Archie/actions/workflows/tests.yml)
![Python](https://img.shields.io/badge/python-3.11%2B-blue) ![Qdrant](https://img.shields.io/badge/vector_DB-Qdrant-red) ![Groq](https://img.shields.io/badge/LLM-Groq-orange) ![Gradio](https://img.shields.io/badge/UI-Gradio-yellow) ![License](https://img.shields.io/badge/license-MIT-green)

**A RAG assistant that answers questions across an entire data & AI engineering stack — from the real documentation, with citations.**

> *"Archie doesn't guess. If it's not in the docs, Archie says so."*

<!-- After deploying, add a screenshot: ![Ask Archie](docs/screenshot.png) and a live link to your Space -->

---

## Why I built this

Engineers working across a big stack spend their day switching between documentation tabs:

- *"How does Kafka handle consumer group rebalancing?"*
- *"Glue or EMR for this job?"*
- *"How do I size Spark executors for memory-heavy workloads?"*

Each answer means opening several sites and stitching things together. Archie is a single conversational interface over the **actual source documentation**. It is told to answer only from what it retrieves, cite its sources, and refuse rather than guess.

**How well does it do that?** I test it with [Parakh-AI](https://github.com/aparna-boda/Parakh-AI) on 16 questions a data engineer might check before confirming something to a client. It passes 14 of 16 rule checks, and at least one of those passes is an incomplete answer. [See every answer](https://github.com/aparna-boda/Parakh-AI/blob/main/suites/ask_archie/results/README.md). That test uses a frozen copy of 25 pages, not the live index.

## What's indexed

Archie covers **four tools in depth**: Spark (26 pages), Kafka (20), Airflow (20) and Iceberg (18). That is 84 documentation pages, about 1,340 chunks (checked 30 Dec 2026).

The other tools below are listed in [`corpus/sources.yaml`](corpus/sources.yaml) but mostly with a single landing page, so expect Archie to say it doesn't know. The Hive page no longer exists, and the dbt, scikit-learn and Athena pages have almost no text. Links on a page are not followed: only listed pages are indexed.

| Category | Tools | Examples |
|---|:---:|---|
| Data Engineering core | 9 | Spark, Kafka, Airflow, dbt, PostgreSQL, Iceberg |
| AI / ML | 8 | LangChain, LlamaIndex, Hugging Face, FastAPI, scikit-learn |
| AWS | 15 | S3, Glue, EMR, Redshift, Lambda, Kinesis |
| GCP | 10 | BigQuery, Dataflow, Pub/Sub, Vertex AI, Composer |
| Anthropic | 4 | Claude API, prompt engineering, Claude Code |

Adding a source is **a config change, not a code change** — add an entry to `sources.yaml` and re-run `python ingest.py`. The **Check sources** workflow opens every page and reports any that can't be read.

## How it works

```
INGESTION (offline, once)
sources.yaml → fetcher → chunker → embedder → Qdrant
              HTML/PDF/MD  512 tokens,  bge-large-en-v1.5
                           50 overlap   (local, 1024-dim)

QUERY (per question)
question ─► embed (BGE query instruction) ─► Qdrant top-20 (cosine ≥ 0.5)
                                                   │
                                     none? ─► "I don't have enough information…"  (no LLM call)
                                                   │
                                 cross-encoder rerank ─► top 5
                                                   │
                  numbered sources + last 10 exchanges + question ─► Groq LLM
                                                   │
                                   answer with [n] citations + source panel
```

**Design choices**

- **Two-stage retrieval** — fast bi-encoder search pulls 20 candidates, then a cross-encoder (`ms-marco-MiniLM-L-6-v2`) reads each (question, chunk) pair together and keeps the best 5. Much better precision than vector search alone.
- **Refusal is built in at two levels** — if nothing clears the similarity threshold, Archie refuses *without calling the LLM*; if the retrieved text doesn't answer the question, the system prompt requires a fixed refusal sentence. Refusals never show citations, so sources are never presented as supporting an answer they don't support.
- **Grounded, numbered citations** — chunks are passed as `[1]…[5]`, the model cites them inline, and the panel shows each source's title, URL and an excerpt.
- **Follow-ups that work** — the last 10 exchanges go to the LLM, and short follow-ups (*"what triggers it?"*) are expanded with the previous question before retrieval so the search knows what "it" is.
- **Questions about several tools** — if a question names two or more indexed tools, each gets its own search and they share the places given to the model, so one can't crowd out the other.
- **BGE query instruction** — queries are prefixed with BGE's retrieval instruction (passages are not), as the model card recommends.
- **Testable by design** — `chat/engine.py` orchestrates the flow with every external dependency injectable, so the whole pipeline is tested offline.

## Tech stack

| Layer | Technology |
|---|---|
| Embeddings | `BAAI/bge-large-en-v1.5` (sentence-transformers, local) |
| Vector DB | Qdrant Cloud |
| Reranker | `cross-encoder/ms-marco-MiniLM-L-6-v2` |
| LLM | `openai/gpt-oss-120b` via Groq (configurable in `config/config.yaml`) |
| UI | Gradio |
| Config | YAML + `.env` |

## Repo structure

```
Ask-Archie/
├── ingest.py              # ingestion entrypoint: fetch → chunk → embed → index
├── ask.py                 # ask from the terminal
├── store.py               # picks the local or cloud search index
├── app.py                 # Gradio UI entrypoint (also the HF Spaces entrypoint)
├── ingestion/             # fetcher, chunker, embedder, indexer
├── retrieval/
│   ├── searcher.py        # query embedding + Qdrant similarity search
│   ├── tools.py           # finds which tools a question names
│   └── reranker.py        # cross-encoder reranking
├── chat/
│   ├── context_builder.py # grounded system prompt, numbered sources, citations
│   ├── memory.py          # per-session conversation history
│   ├── llm.py             # Groq client with friendly error handling
│   └── engine.py          # search → rerank → prompt → LLM → citations
├── corpus/sources.yaml    # documentation sources
├── config/config.yaml     # chunking, retrieval, model settings
├── tests/                 # offline test suite
└── PRD.md                 # product requirements & design
```

## Quick start

```bash
git clone https://github.com/aparna-boda/Ask-Archie.git
cd Ask-Archie
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

cp .env.example .env        # then fill in:
# GROQ_API_KEY=...          (free at console.groq.com)

python ingest.py            # build the index (one-time; can take an hour or more on a laptop)

python app.py               # web app at http://localhost:7860
python ask.py "Can I reduce the number of partitions of a Kafka topic?"   # one answer
python ask.py               # a conversation in the terminal, with follow-ups
```

The index is kept in a local folder, `.archie-index/`. No Qdrant account is needed. Only one program can use that folder at a time, so close the web app before using the terminal. To use Qdrant's cloud instead, for example to put Archie online, set both `QDRANT_URL` and `QDRANT_API_KEY` in `.env`.

Tip: to try it quickly, trim `corpus/sources.yaml` to a few tools before running `ingest.py`.

## Deploy to Hugging Face Spaces

1. Create a new **Gradio** Space and push this repo to it (the YAML header at the top of this README configures it).
2. In the Space's **Settings → Secrets**, add `GROQ_API_KEY`, `QDRANT_URL` and `QDRANT_API_KEY`.
3. Build the cloud index by running `python ingest.py` with those keys set, or the **Build index** workflow. The Space reads that index — no ingestion runs on the Space.

## Tests

```bash
pip install pyyaml python-dotenv qdrant-client groq gradio requests beautifulsoup4 pymupdf pytest
python -m pytest -q tests
```

53 tests, all offline — Qdrant, the cross-encoder and Groq are replaced with small fakes:

- **Retrieval** — payload mapping, search parameters from config, rerank ordering and truncation
- **Prompting** — numbered sources, history placement, grounding rules in the system prompt
- **Citations** — required Source/URL/Excerpt format, truncation, de-duplication
- **Engine** — answers with citations, refusal without an LLM call, refusal hides citations, follow-up context
- **App** — the UI builds, callbacks update chat/citations, errors surface politely, clear resets memory

GitHub Actions runs them on every push.

## Design doc

Requirements, chunking and retrieval strategy, and success metrics are in [PRD.md](PRD.md).

---

Built by [Aparna Kotakonda](https://github.com/aparna-boda) · [LinkedIn](https://www.linkedin.com/in/aparna-kotakonda/)
