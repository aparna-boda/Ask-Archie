# Product Requirements Document — Ask Archie

**Repository:** `ask-archie`
**Author:** Aparna Kotakonda
**Status:** In Progress
**Version:** 1.0

---

## Table of Contents

1. [Overview](#overview)
2. [Problem Statement](#problem-statement)
3. [Goals](#goals)
4. [Non-Goals](#non-goals)
5. [Users](#users)
6. [Functional Requirements](#functional-requirements)
7. [Non-Functional Requirements](#non-functional-requirements)
8. [System Architecture](#system-architecture)
9. [Data Flow](#data-flow)
10. [Document Corpus](#document-corpus)
11. [Chunking Strategy](#chunking-strategy)
12. [Retrieval Strategy](#retrieval-strategy)
13. [Database Schema](#database-schema)
14. [Tech Stack](#tech-stack)
15. [Repo Structure](#repo-structure)
16. [Configuration](#configuration)
17. [Success Metrics](#success-metrics)

---

## Overview

Ask Archie is a RAG (Retrieval-Augmented Generation) chatbot that answers questions about the complete documentation corpus of a senior data and AI engineer's technology stack. Archie retrieves relevant documentation chunks, reranks them for accuracy, and generates grounded answers with full source citations. It aims never to go beyond what the retrieved documents support.

The corpus spans Data Engineering core tools, AI/ML frameworks, AWS services, GCP services, and Anthropic/Claude documentation — making Archie a single conversational interface across an entire engineering knowledge base.

**GitHub Repo:** `ask-archie`
**Live Demo:** HuggingFace Spaces (post-deployment)

---

## Problem Statement

Engineers working across a large technology stack constantly switch between documentation tabs, search engines, and memory to answer questions like:

- "How does Kafka handle consumer group rebalancing?"
- "What is the difference between Glue and EMR for this use case?"
- "How do I configure a Spark executor for memory-intensive jobs?"
- "What does the Claude API return when the context window is exceeded?"

Each of these requires opening multiple documentation sites, reading long pages, and synthesising information. There is no single conversational interface that spans an entire engineering stack and answers questions from the actual source documentation with citations.

---

## Goals

- Ingest, chunk, embed, and index documentation for the full engineering stack corpus
- Answer questions conversationally using only retrieved documentation
- Retrieve the most relevant chunks using similarity search + reranking
- Cite every answer with the full source URL and the relevant chunk excerpt
- Maintain conversation history within a session so follow-up questions have context
- Deploy a public demo on HuggingFace Spaces accessible via a live URL
- Write a clean, modular ingestion pipeline that can add new documentation sources with a config change

---

## Non-Goals

- Answering questions beyond the indexed documentation corpus
- Real-time documentation updates (corpus is a point-in-time snapshot)
- User authentication or personalisation
- Multi-user session management (single-user session only)
- Fine-tuning or training a custom model
- Supporting non-English documentation
- Automated corpus refresh scheduling

---

## Users

### Data / AI Engineer (Primary)
Asks technical questions about tools in their stack during day-to-day work. Needs:
- Fast, accurate answers from actual documentation
- Clear citations so they can verify and read more
- Conversational follow-up within the same session

### Interviewer / Recruiter (Portfolio viewer)
Views the live demo to assess technical depth. Needs:
- Impressive scope of documentation covered
- Clean, professional UI
- Visible citations that demonstrate grounding

---

## Functional Requirements

### FR-1 Document Ingestion Pipeline
- Fetch documentation for all tools in the corpus (see Document Corpus section)
- Support multiple source types: HTML pages, PDFs, markdown files
- Normalise all documents to plain text before chunking
- Store raw documents with metadata: tool name, category, source URL, fetch date
- Pipeline must be re-runnable — skip already-fetched documents

### FR-2 Chunking
- Split documents into fixed-size chunks of 512 tokens
- Use 50 token overlap between consecutive chunks to preserve context at boundaries
- Each chunk must carry metadata:
  - `tool` — e.g. Apache Spark
  - `category` — e.g. DE Core
  - `source_url` — full URL of the source page
  - `chunk_index` — position of chunk within the document
  - `doc_title` — title of the source page or section

### FR-3 Embedding
- Embed all chunks using a HuggingFace sentence transformer model locally
- Model: `BAAI/bge-large-en-v1.5` (strong retrieval performance, free, local)
- Embedding dimensions: 1024
- Process in batches to manage memory
- Store embeddings in Qdrant cloud with full chunk metadata

### FR-4 Retrieval
- On each user query:
  1. Embed the query using the same HuggingFace model
  2. Retrieve top 20 candidate chunks from Qdrant via cosine similarity
  3. Rerank the 20 candidates using a cross-encoder reranker
     - Model: `cross-encoder/ms-marco-MiniLM-L-6-v2` (fast, accurate, free)
  4. Pass top 5 reranked chunks to the LLM as context

### FR-5 Answer Generation
- Send retrieved chunks + conversation history + user query to Groq LLM
- Model: `openai/gpt-oss-120b` via Groq API (fast inference, free tier) — replaces `llama3-8b-8192` and `llama-3.3-70b-versatile`, both since retired by Groq
- System prompt must enforce:
  - Answer only from retrieved context
  - If context does not contain the answer → say "I don't have enough information in the indexed documentation to answer this accurately"
  - Never generate information not present in the retrieved chunks
  - Always cite sources in the answer

### FR-6 Citations
- Every answer must include citations in this format:
```
Source: Apache Kafka Documentation — Consumer Groups
URL: https://kafka.apache.org/documentation/#consumergroup
Excerpt: "...the relevant chunk text here..."
```
- Multiple sources cited if multiple chunks contributed to the answer
- Citations appear below the answer, clearly separated

### FR-7 Conversation Memory
- Maintain conversation history within a session (last 10 exchanges)
- Pass conversation history to the LLM on every query so follow-up questions have context
- Example:
  - Q1: "How does Kafka handle rebalancing?"
  - Q2: "What triggers it?" ← Archie understands "it" refers to rebalancing
- Session history resets on page refresh

### FR-8 Gradio UI
- Chat interface with:
  - Message input box
  - Chat history display
  - Citations panel below each answer
  - Corpus coverage panel (list of tools indexed)
  - Clear conversation button
- Must run locally: `python app.py`
- Must deploy to HuggingFace Spaces with no code changes

---

## Non-Functional Requirements

### NFR-1 No Hallucination
- LLM must be constrained via system prompt to answer only from retrieved context
- If retrieved chunks do not contain the answer, Archie must say so explicitly
- This is enforced at prompt level — not a guardrail library

### NFR-2 Grounded Citations
- Every answer must cite the source URL and excerpt
- No answer is returned without at least one citation
- If no relevant chunks are retrieved above a confidence threshold, return "insufficient context" response

### NFR-3 Modularity
- Ingestion, chunking, embedding, and retrieval must be separate modules
- Adding a new documentation source requires only a config change — no code change

### NFR-4 Retrieval Quality
- Reranking step is mandatory — raw similarity search alone is insufficient for this corpus size
- Top K for initial retrieval: 20 (configurable)
- Top K after reranking: 5 (configurable)

### NFR-5 Local Embedding
- All embedding runs locally using HuggingFace — no API cost
- Embedding is a one-time offline process — results stored in Qdrant
- Re-embedding only required when corpus is updated

### NFR-6 Portability
- Must run locally after `.env` setup with a single command
- HuggingFace Spaces deployment requires only `GROQ_API_KEY` and `QDRANT_URL` + `QDRANT_API_KEY` as secrets

---

## System Architecture

```
┌─────────────────────────────────────────────────────────────────┐
│                    INGESTION PIPELINE                           │
│                  (run once, offline)                            │
│                                                                 │
│  [Doc Sources] → [Fetcher] → [Chunker] → [Embedder] → [Qdrant] │
│                                                                 │
│  Sources: HTML, PDF, Markdown                                   │
│  Chunker: 512 tokens, 50 overlap                                │
│  Embedder: BAAI/bge-large-en-v1.5 (local HuggingFace)          │
│  Store: Qdrant cloud (free tier)                                │
└─────────────────────────────────────────────────────────────────┘
                              │
                              │ (one-time index build)
                              ▼
┌─────────────────────────────────────────────────────────────────┐
│                      QDRANT VECTOR STORE                        │
│              ~1.4K chunks + metadata + embeddings               │
└─────────────────────────────────────────────────────────────────┘
                              │
                              │ (query time)
                              ▼
┌─────────────────────────────────────────────────────────────────┐
│                      QUERY PIPELINE                             │
│                                                                 │
│  User Query                                                     │
│      ↓                                                          │
│  [Query Embedder]  (same HuggingFace model)                     │
│      ↓                                                          │
│  [Qdrant Similarity Search]  top 20 candidates                  │
│      ↓                                                          │
│  [Cross-Encoder Reranker]  top 5 reranked chunks                │
│      ↓                                                          │
│  [Context Builder]  chunks + metadata + conversation history    │
│      ↓                                                          │
│  [Groq LLM]  openai/gpt-oss-120b                                │
│      ↓                                                          │
│  [Answer + Citations]                                           │
│      ↓                                                          │
│  [Gradio UI]  → User                                            │
└─────────────────────────────────────────────────────────────────┘
```

---

## Data Flow

```
Document (raw HTML / PDF / Markdown)
        ↓  [Fetcher]
Plain text + metadata
  - tool: "Apache Kafka"
  - category: "DE Core"
  - source_url: "https://kafka.apache.org/documentation/"
  - doc_title: "Kafka Documentation"
        ↓  [Chunker: 512 tokens, 50 overlap]
Chunk
  - text: "...chunk content..."
  - tool: "Apache Kafka"
  - category: "DE Core"
  - source_url: "https://kafka.apache.org/documentation/"
  - doc_title: "Kafka Documentation"
  - chunk_index: 4
        ↓  [Embedder: BAAI/bge-large-en-v1.5]
Vector
  - embedding: [1024 floats]
  - payload: {all chunk metadata}
        ↓  [Qdrant upsert]
Stored in Qdrant collection: "archie-docs"
```

---

## Document Corpus

> **Measured on 30 Dec 2026:** 126 pages are listed and 125 can be read, giving about 1,440 chunks. Spark, Kafka, Airflow and Iceberg make up about 1,340 of them. The estimates below describe the original ambition of indexing every page of every site. They were never measured, and the fetcher does not follow links.

| Category | Tools | Original estimate |
|---|---|---|
| DE Core | Apache Spark, Kafka + KIPs, Airflow + AIPs, dbt + RFCs, PostgreSQL, Iceberg, Hive, Presto/Trino | ~180K |
| AI / ML | LangChain, LlamaIndex, HuggingFace, FastAPI, Streamlit, Python Docs, Scikit-learn, Ray | ~100K |
| AWS | S3, EC2, Lambda, RDS, Glue, EMR, Redshift, IAM, CloudWatch, Step Functions, ECS/EKS, Athena, Kinesis, VPC | ~85K |
| GCP | BigQuery, GCS, Dataflow, Pub/Sub, Cloud Run, Vertex AI, IAM, Cloud Composer, Dataproc, Looker Studio | ~65K |
| Anthropic | Claude API Reference, Prompt Engineering Guide, Model Docs, Claude Code Docs | ~15K |
| **Total** | | **~445K chunks** |

---

## Chunking Strategy

```
Document text (plain)
        ↓
Tokenise using HuggingFace tokenizer
        ↓
Split into windows of 512 tokens
with 50 token overlap between windows

Example (simplified):
  Tokens: [1, 2, 3, ... 600]

  Chunk 1: tokens [1   → 512]
  Chunk 2: tokens [462 → 600]  (overlap starts at 512-50=462)
```

- 512 tokens ≈ 350–400 words per chunk
- 50 token overlap ensures sentences split at boundaries are covered by both chunks
- Each chunk independently carries full metadata for citation

---

## Retrieval Strategy

```
User query: "How does Kafka handle consumer group rebalancing?"
        ↓
Step 1 — Query embedding
  embed(query) → query_vector [1024 floats]
        ↓
Step 2 — Similarity search (Qdrant)
  cosine_similarity(query_vector, all_vectors)
  → top 20 candidates returned
        ↓
Step 3 — Reranking (cross-encoder)
  cross-encoder/ms-marco-MiniLM-L-6-v2
  scores each (query, chunk) pair directly
  → top 5 chunks selected by reranker score
        ↓
Step 4 — Context assembly
  top 5 chunks + metadata assembled into prompt context
  + last 10 conversation exchanges appended
        ↓
Step 5 — LLM generation (Groq)
  answer generated strictly from context
  citations extracted from chunk metadata
```

**Why reranking:**
Bi-encoder similarity (Qdrant) is fast but approximate — it encodes query and chunks independently. Cross-encoder reranking scores query-chunk pairs together, capturing deeper relevance. Combining both gives speed + accuracy.

---

## Database Schema

### Qdrant Collection: `archie-docs`

```
Collection: archie-docs
Vector size: 1024
Distance: Cosine

Point schema:
{
  "id": "<uuid>",
  "vector": [1024 floats],
  "payload": {
    "text": "chunk content",
    "tool": "Apache Kafka",
    "category": "DE Core",
    "source_url": "https://kafka.apache.org/documentation/",
    "doc_title": "Kafka Documentation — Consumer Groups",
    "chunk_index": 4,
    "ingested_at": "2024-01-15T10:30:00Z"
  }
}
```

### Qdrant Collection: `archie-corpus-log`

Tracks which documents have been ingested to support re-runnable pipeline:

```
{
  "id": "<uuid>",
  "vector": [1 float — dummy],
  "payload": {
    "tool": "Apache Kafka",
    "source_url": "https://kafka.apache.org/documentation/",
    "chunk_count": 342,
    "ingested_at": "2024-01-15T10:30:00Z",
    "status": "complete"
  }
}
```

---

## Tech Stack

| Layer | Tool | Reason |
|---|---|---|
| Language | Python 3.11 | Standard |
| Doc fetching | `requests` + `beautifulsoup4` | HTML scraping |
| PDF parsing | `pymupdf` | PDF text extraction |
| Chunking | `tiktoken` | Token-accurate splitting |
| Embedding model | `BAAI/bge-large-en-v1.5` via HuggingFace | Free, local, strong retrieval performance |
| Reranker model | `cross-encoder/ms-marco-MiniLM-L-6-v2` | Fast, accurate, free |
| Embedding library | `sentence-transformers` | Wraps HuggingFace models cleanly |
| Vector store | Qdrant cloud (free tier) | 1GB dedicated, designed for vectors |
| Qdrant client | `qdrant-client` | Official Python client |
| LLM | `openai/gpt-oss-120b` via Groq API | Fast inference, free tier |
| Groq client | `groq` | Official Python client |
| UI | Gradio | Fast to build, HuggingFace native |
| Deployment | HuggingFace Spaces | Free, live URL, Gradio native |
| Config | `python-dotenv` + `config.yaml` | Secrets out of code |
| Logging | Python `logging` | Structured pipeline logs |

---

## Repo Structure

```
ask-archie/
│
├── ingestion/
│   ├── fetcher.py          # fetch and normalise docs from URLs
│   ├── chunker.py          # split text into 512-token chunks with overlap
│   ├── embedder.py         # embed chunks using HuggingFace model locally
│   └── indexer.py          # upsert embeddings + metadata into Qdrant
│
├── retrieval/
│   ├── searcher.py         # query embedding + Qdrant similarity search
│   └── reranker.py         # cross-encoder reranking of candidates
│
├── chat/
│   ├── context_builder.py  # assemble retrieved chunks into LLM prompt
│   ├── memory.py           # conversation history management
│   └── llm.py              # Groq API call + response parsing
│
├── app.py                  # Gradio UI entrypoint
├── ingest.py               # ingestion pipeline entrypoint
│
├── corpus/
│   └── sources.yaml        # all doc sources with tool, category, URLs
│
├── config/
│   └── config.yaml         # chunking, retrieval, model config
│
├── logs/
│   └── ingestion.log       # ingestion run logs
│
├── requirements.txt        # pinned dependencies
├── .env.example            # environment variable template
├── .gitignore
├── PRD.md                  # this document
└── README.md               # setup guide and project overview
```

---

## Configuration

**config/config.yaml**
```yaml
chunking:
  chunk_size: 512
  chunk_overlap: 50

retrieval:
  initial_top_k: 20
  reranked_top_k: 5
  similarity_threshold: 0.5

embedding:
  model_name: "BAAI/bge-large-en-v1.5"
  batch_size: 64

reranker:
  model_name: "cross-encoder/ms-marco-MiniLM-L-6-v2"

llm:
  model: "openai/gpt-oss-120b"
  max_tokens: 4096
  reasoning_effort: "low"
  temperature: 0.1

memory:
  max_history: 10

qdrant:
  collection_name: "archie-docs"
  log_collection: "archie-corpus-log"
  vector_size: 1024
  distance: "Cosine"
```

**.env**
```
GROQ_API_KEY=your_groq_api_key
QDRANT_URL=https://your-cluster.qdrant.io
QDRANT_API_KEY=your_qdrant_api_key
```

---

## Success Metrics

| Metric | Target |
|---|---|
| Listed pages indexed | Every page in `sources.yaml` can be read and is in Qdrant |
| Answer grounded in retrieved docs | Every answer cites at least one valid source. Measured with Parakh-AI: 12 of 12 answers (one run, 29 Dec 2026) |
| Correct and complete answers | Not met yet: testing on 29 Dec 2026 found an answer that cited real sources but left out a key fact. Target to be set once answers can be scored reliably |
| Retrieval returns relevant chunks | Top 5 reranked chunks relevant to query |
| Conversation follow-up works | Follow-up questions correctly use session history |
| Dashboard live on HuggingFace Spaces | Public URL accessible |
| README enables setup from scratch | New developer can run locally after reading README |

---

> "Archie doesn't guess. If it's not in the docs, Archie says so."
