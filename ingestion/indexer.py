"""Upsert embedded chunks + metadata into Qdrant, and log per-document ingestion status."""

import logging
import os
import time
import uuid
from collections import defaultdict
from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path

import yaml
from dotenv import load_dotenv
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, PointStruct, VectorParams

BASE_DIR = Path(__file__).resolve().parent.parent
CONFIG_PATH = BASE_DIR / "config" / "config.yaml"
LOG_PATH = BASE_DIR / "logs" / "ingestion.log"

DEFAULT_TIMEOUT = 30
LOG_VECTOR_SIZE = 1
# Fixed namespace for deterministic point IDs — same (source_url, chunk_index)
# always maps to the same UUID, so re-running upsert overwrites rather than duplicates.
ID_NAMESPACE = uuid.NAMESPACE_URL


def get_logger():
    logger = logging.getLogger("ingestion.indexer")
    if logger.handlers:
        return logger
    logger.setLevel(logging.INFO)
    LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    fmt = logging.Formatter("%(asctime)s | %(levelname)s | %(name)s | %(message)s")
    file_handler = logging.FileHandler(LOG_PATH)
    file_handler.setFormatter(fmt)
    stream_handler = logging.StreamHandler()
    stream_handler.setFormatter(fmt)
    logger.addHandler(file_handler)
    logger.addHandler(stream_handler)
    return logger


logger = get_logger()


def load_config(path=CONFIG_PATH):
    with open(path, "r") as f:
        return yaml.safe_load(f)


@lru_cache(maxsize=1)
def get_qdrant_client():
    """One QdrantClient per process — cached so callers share a single connection."""
    load_dotenv()
    url = os.getenv("QDRANT_URL")
    api_key = os.getenv("QDRANT_API_KEY")
    if not url or not api_key:
        raise RuntimeError("QDRANT_URL and QDRANT_API_KEY must be set in .env to index into Qdrant")
    return QdrantClient(url=url, api_key=api_key, timeout=DEFAULT_TIMEOUT)


def ensure_collections(client, config):
    qdrant_config = config.get("qdrant", {})
    docs_collection = qdrant_config.get("collection_name", "archie-docs")
    log_collection = qdrant_config.get("log_collection", "archie-corpus-log")
    vector_size = qdrant_config.get("vector_size", 1024)
    distance = Distance(qdrant_config.get("distance", "Cosine"))

    existing = {c.name for c in client.get_collections().collections}

    if docs_collection not in existing:
        client.create_collection(
            collection_name=docs_collection,
            vectors_config=VectorParams(size=vector_size, distance=distance),
        )
        logger.info(f"Created collection | name={docs_collection} | vector_size={vector_size} | distance={distance.value}")
    else:
        logger.info(f"Collection exists | name={docs_collection}")

    # Lets search filter by tool. Safe to repeat: it does nothing if the index is there.
    client.create_payload_index(docs_collection, field_name="tool", field_schema="keyword")

    if log_collection not in existing:
        client.create_collection(
            collection_name=log_collection,
            vectors_config=VectorParams(size=LOG_VECTOR_SIZE, distance=distance),
        )
        logger.info(f"Created collection | name={log_collection} | vector_size={LOG_VECTOR_SIZE} | distance={distance.value}")
    else:
        logger.info(f"Collection exists | name={log_collection}")

    return docs_collection, log_collection


def group_by_document(pairs):
    """Group (vector, chunk) pairs by (tool, source_url) so batching/logging stays per-document."""
    groups = defaultdict(list)
    for vector, chunk in pairs:
        key = (chunk.get("tool"), chunk.get("source_url"))
        groups[key].append((vector, chunk))
    return groups


def batch_iterable(items, batch_size):
    for i in range(0, len(items), batch_size):
        yield items[i : i + batch_size]


def chunk_point_id(source_url, chunk_index):
    return str(uuid.uuid5(ID_NAMESPACE, f"{source_url}#chunk-{chunk_index}"))


def log_point_id(source_url):
    return str(uuid.uuid5(ID_NAMESPACE, f"{source_url}#log"))


def build_point(vector, chunk):
    return PointStruct(
        id=chunk_point_id(chunk.get("source_url"), chunk.get("chunk_index")),
        vector=vector,
        payload={
            "text": chunk.get("text"),
            "tool": chunk.get("tool"),
            "category": chunk.get("category"),
            "source_url": chunk.get("source_url"),
            "doc_title": chunk.get("doc_title"),
            "chunk_index": chunk.get("chunk_index"),
        },
    )


def write_corpus_log(client, log_collection, tool, source_url, chunk_count):
    client.upsert(
        collection_name=log_collection,
        points=[
            PointStruct(
                id=log_point_id(source_url),
                vector=[0.0],
                payload={
                    "tool": tool,
                    "source_url": source_url,
                    "chunk_count": chunk_count,
                    "ingested_at": datetime.now(timezone.utc).isoformat(),
                    "status": "complete",
                },
            )
        ],
    )


def index_chunks(pairs, config_path=CONFIG_PATH):
    start = time.perf_counter()
    config = load_config(config_path)
    batch_size = config.get("pipeline", {}).get("batch_size", 100)

    client = get_qdrant_client()
    docs_collection, log_collection = ensure_collections(client, config)

    groups = group_by_document(pairs)
    logger.info(f"Index run started | input_count={len(pairs)} | documents={len(groups)} | batch_size={batch_size}")

    total_upserted = 0
    had_errors = False

    for (tool, source_url), group_pairs in groups.items():
        doc_upserted = 0
        batches = list(batch_iterable(group_pairs, batch_size))
        total_batches = len(batches)

        for batch_num, batch in enumerate(batches, start=1):
            batch_start = time.perf_counter()
            points = [build_point(vector, chunk) for vector, chunk in batch]
            try:
                client.upsert(collection_name=docs_collection, points=points)
                duration = time.perf_counter() - batch_start
                doc_upserted += len(points)
                total_upserted += len(points)
                logger.info(
                    f"tool={tool} | batch={batch_num}/{total_batches} | chunks_upserted={len(points)} | duration={duration:.2f}s"
                )
            except Exception as e:
                duration = time.perf_counter() - batch_start
                had_errors = True
                logger.error(
                    f"FAIL | tool={tool} | source_url={source_url} | batch={batch_num}/{total_batches} "
                    f"| duration={duration:.2f}s | error={e}"
                )

        if doc_upserted > 0:
            try:
                write_corpus_log(client, log_collection, tool, source_url, doc_upserted)
                logger.info(f"Logged | tool={tool} | source_url={source_url} | chunk_count={doc_upserted} | status=complete")
            except Exception as e:
                had_errors = True
                logger.error(f"FAIL to write corpus log | tool={tool} | source_url={source_url} | error={e}")
        else:
            had_errors = True
            logger.error(f"SKIP corpus log (no chunks upserted) | tool={tool} | source_url={source_url}")

    total_duration = time.perf_counter() - start
    status = "success" if not had_errors else "completed_with_errors"
    logger.info(
        f"Index run complete | total_chunks_upserted={total_upserted} | duration={total_duration:.2f}s | status={status}"
    )
    return total_upserted
