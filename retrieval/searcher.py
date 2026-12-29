"""Query embedding + Qdrant similarity search (FR-4, steps 1-2)."""

import logging
import os
from functools import lru_cache
from pathlib import Path

import yaml
from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent.parent
CONFIG_PATH = BASE_DIR / "config" / "config.yaml"

# BGE v1.5 models retrieve best when *queries* (not passages) carry this
# instruction. Passages were embedded without it at ingestion time.
DEFAULT_QUERY_INSTRUCTION = "Represent this sentence for searching relevant passages: "

PAYLOAD_FIELDS = ("text", "tool", "category", "source_url", "doc_title", "chunk_index")

logger = logging.getLogger("retrieval.searcher")


def load_config(path=CONFIG_PATH):
    with open(path, "r") as f:
        return yaml.safe_load(f)


@lru_cache(maxsize=1)
def get_embedding_model(model_name):
    """Load the same sentence-transformer used at ingestion, once per process."""
    from sentence_transformers import SentenceTransformer  # heavy import, deferred

    return SentenceTransformer(model_name, device="cpu")


@lru_cache(maxsize=1)
def get_qdrant_client():
    from qdrant_client import QdrantClient

    load_dotenv()
    url = os.getenv("QDRANT_URL")
    api_key = os.getenv("QDRANT_API_KEY")
    if not url or not api_key:
        raise RuntimeError("QDRANT_URL and QDRANT_API_KEY must be set (in .env locally, or as Space secrets)")
    return QdrantClient(url=url, api_key=api_key, timeout=30)


def embed_query(query, config):
    embedding_cfg = config.get("embedding", {})
    model = get_embedding_model(embedding_cfg.get("model_name", "BAAI/bge-large-en-v1.5"))
    instruction = config.get("retrieval", {}).get("query_instruction", DEFAULT_QUERY_INSTRUCTION)
    vector = model.encode(instruction + query, normalize_embeddings=True, show_progress_bar=False)
    return vector.tolist()


def search(query, config=None, client=None, embed_fn=None, tool=None):
    """Return the top-k chunks for `query` above the similarity threshold.

    Each result is a dict with the chunk payload fields plus `score`
    (cosine similarity). `tool` limits the search to one tool's documentation.
    `client` and `embed_fn` are injectable for tests.
    """
    config = config or load_config()
    retrieval_cfg = config.get("retrieval", {})
    top_k = retrieval_cfg.get("initial_top_k", 20)
    threshold = retrieval_cfg.get("similarity_threshold", 0.5)
    collection = config.get("qdrant", {}).get("collection_name", "archie-docs")

    client = client or get_qdrant_client()
    vector = (embed_fn or (lambda q: embed_query(q, config)))(query)

    query_filter = None
    if tool:
        from qdrant_client.models import FieldCondition, Filter, MatchValue

        query_filter = Filter(must=[FieldCondition(key="tool", match=MatchValue(value=tool))])

    response = client.query_points(
        collection_name=collection,
        query=vector,
        query_filter=query_filter,
        limit=top_k,
        score_threshold=threshold,
        with_payload=True,
    )

    results = []
    for point in response.points:
        payload = point.payload or {}
        hit = {field: payload.get(field) for field in PAYLOAD_FIELDS}
        hit["score"] = float(point.score)
        results.append(hit)

    logger.info(
        "search | query=%r | tool=%s | candidates=%d | threshold=%.2f",
        query, tool or "all", len(results), threshold,
    )
    return results
