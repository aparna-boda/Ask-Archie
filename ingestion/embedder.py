"""Embed chunks with a local HuggingFace sentence-transformer model."""

import logging
import time
from pathlib import Path

import torch
import yaml
from sentence_transformers import SentenceTransformer

BASE_DIR = Path(__file__).resolve().parent.parent
CONFIG_PATH = BASE_DIR / "config" / "config.yaml"
LOG_PATH = BASE_DIR / "logs" / "ingestion.log"


def get_logger():
    logger = logging.getLogger("ingestion.embedder")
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


def load_model(model_name):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    start = time.perf_counter()
    model = SentenceTransformer(model_name, device=device)
    duration = time.perf_counter() - start
    logger.info(f"Model loaded | model={model_name} | device={device} | duration={duration:.2f}s")
    return model


def batch_iterable(items, batch_size):
    for i in range(0, len(items), batch_size):
        yield items[i : i + batch_size]


def embed_chunks(chunks, config_path=CONFIG_PATH):
    start = time.perf_counter()
    config = load_config(config_path)
    embedding_config = config.get("embedding", {})
    model_name = embedding_config.get("model_name", "BAAI/bge-large-en-v1.5")
    batch_size = embedding_config.get("batch_size", 64)
    expected_dim = config.get("qdrant", {}).get("vector_size", 1024)

    logger.info(f"Embed run started | input_count={len(chunks)} | model={model_name} | batch_size={batch_size}")

    # Model is loaded once here and reused for every batch below.
    model = load_model(model_name)

    total_batches = (len(chunks) + batch_size - 1) // batch_size if chunks else 0
    results = []

    for batch_num, batch in enumerate(batch_iterable(chunks, batch_size), start=1):
        batch_start = time.perf_counter()
        texts = [chunk.get("text", "") for chunk in batch]
        vectors = model.encode(
            texts,
            batch_size=batch_size,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        batch_duration = time.perf_counter() - batch_start

        for chunk, vector in zip(batch, vectors):
            vector_list = vector.tolist()
            if len(vector_list) != expected_dim:
                logger.error(
                    f"Unexpected embedding dimension | expected={expected_dim} | got={len(vector_list)} "
                    f"| doc_title={chunk.get('doc_title')} | chunk_index={chunk.get('chunk_index')}"
                )
            results.append((vector_list, chunk))

        logger.info(
            f"batch={batch_num}/{total_batches} | chunks_in_batch={len(batch)} | duration={batch_duration:.2f}s"
        )

    total_duration = time.perf_counter() - start
    logger.info(
        f"Embed run complete | input_count={len(chunks)} | output_count={len(results)} | duration={total_duration:.2f}s"
    )
    return results
