"""Ingestion pipeline entrypoint — orchestrates fetch -> chunk -> embed -> index. No business logic here."""

import logging
import sys
import time
import traceback
from pathlib import Path

import yaml
from dotenv import load_dotenv

from ingestion.chunker import chunk_documents
from ingestion.embedder import embed_chunks
from ingestion.fetcher import fetch_all_sources
from ingestion.indexer import index_chunks

BASE_DIR = Path(__file__).resolve().parent
CONFIG_PATH = BASE_DIR / "config" / "config.yaml"
LOG_PATH = BASE_DIR / "logs" / "ingestion.log"


def get_logger():
    logger = logging.getLogger("ingest")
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


def print_summary(counts, duration, status):
    lines = [
        "",
        "==================== INGESTION SUMMARY ====================",
        f"Docs fetched:     {counts['docs_fetched']}",
        f"Chunks produced:  {counts['chunks_produced']}",
        f"Chunks embedded:  {counts['chunks_embedded']}",
        f"Chunks indexed:   {counts['chunks_indexed']}",
        f"Duration:         {duration:.2f}s",
        f"Status:           {status}",
        "=============================================================",
    ]
    summary = "\n".join(lines)
    print(summary)
    logger.info(summary)


def run_pipeline():
    start = time.perf_counter()
    counts = {
        "docs_fetched": 0,
        "chunks_produced": 0,
        "chunks_embedded": 0,
        "chunks_indexed": 0,
    }
    status = "FAILED"

    try:
        load_dotenv()
        logger.info(f"Environment loaded from .env")

        load_config(CONFIG_PATH)
        logger.info(f"Config loaded from {CONFIG_PATH}")

        logger.info("Ingestion pipeline started")

        documents = fetch_all_sources(config_path=CONFIG_PATH)
        counts["docs_fetched"] = len(documents)

        chunks = chunk_documents(documents, config_path=CONFIG_PATH)
        counts["chunks_produced"] = len(chunks)

        embedded_pairs = embed_chunks(chunks, config_path=CONFIG_PATH)
        counts["chunks_embedded"] = len(embedded_pairs)

        total_indexed = index_chunks(embedded_pairs, config_path=CONFIG_PATH)
        counts["chunks_indexed"] = total_indexed

        status = "SUCCESS"
    except Exception:
        logger.error("Ingestion pipeline FAILED")
        logger.error(traceback.format_exc())

    duration = time.perf_counter() - start
    print_summary(counts, duration, status)

    if status == "FAILED":
        sys.exit(1)


if __name__ == "__main__":
    run_pipeline()
