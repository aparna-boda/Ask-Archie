"""Split fetched documents into fixed-size, overlapping token chunks."""

import logging
import time
from pathlib import Path

import tiktoken
import yaml

BASE_DIR = Path(__file__).resolve().parent.parent
CONFIG_PATH = BASE_DIR / "config" / "config.yaml"
LOG_PATH = BASE_DIR / "logs" / "ingestion.log"

# cl100k_base is used for chunking speed. BAAI/bge-large-en-v1.5 uses a
# different tokenizer, so chunk sizes here are approximate — the embedder
# will silently truncate any chunk that exceeds its 512-token limit.
# To fix: swap in AutoTokenizer.from_pretrained("BAAI/bge-large-en-v1.5")
# if exact token alignment is needed.
TIKTOKEN_ENCODING = "cl100k_base"


def get_logger():
    logger = logging.getLogger("ingestion.chunker")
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


def chunk_token_windows(text, encoding, chunk_size, chunk_overlap, min_chunk_tokens):
    """Slide a chunk_size window over the token stream, stepping by (chunk_size - overlap)."""
    tokens = encoding.encode(text)
    n = len(tokens)
    if n == 0:
        return [], 0

    step = chunk_size - chunk_overlap
    windows = []
    discarded = 0
    i = 0

    while i < n:
        window = tokens[i : i + chunk_size]
        if len(window) < min_chunk_tokens:
            discarded += 1
            break
        windows.append(window)
        if i + chunk_size >= n:
            break
        i += step

    return windows, discarded


def chunk_document(document, encoding, chunk_size, chunk_overlap, min_chunk_tokens):
    text = document.get("text", "")
    windows, discarded = chunk_token_windows(text, encoding, chunk_size, chunk_overlap, min_chunk_tokens)

    chunks = []
    for chunk_index, window in enumerate(windows):
        chunks.append(
            {
                "text": encoding.decode(window),
                "tool": document.get("tool"),
                "category": document.get("category"),
                "source_url": document.get("source_url"),
                "doc_title": document.get("doc_title"),
                "chunk_index": chunk_index,
            }
        )
    return chunks, discarded


def chunk_documents(documents, config_path=CONFIG_PATH):
    start = time.perf_counter()
    config = load_config(config_path)
    chunking_config = config.get("chunking", {})
    chunk_size = chunking_config.get("chunk_size", 512)
    chunk_overlap = chunking_config.get("chunk_overlap", 50)
    min_chunk_tokens = chunking_config.get("min_chunk_tokens", 50)
    encoding = tiktoken.get_encoding(TIKTOKEN_ENCODING)

    logger.info(
        f"Chunk run started | input_count={len(documents)} | chunk_size={chunk_size} "
        f"| chunk_overlap={chunk_overlap} | min_chunk_tokens={min_chunk_tokens}"
    )

    all_chunks = []
    total_discarded = 0

    for document in documents:
        doc_chunks, discarded = chunk_document(document, encoding, chunk_size, chunk_overlap, min_chunk_tokens)
        all_chunks.extend(doc_chunks)
        total_discarded += discarded
        logger.info(
            f"doc_title={document.get('doc_title')} | chunks_produced={len(doc_chunks)} | chunks_discarded={discarded}"
        )

    duration = time.perf_counter() - start
    logger.info(
        f"Chunk run complete | input_count={len(documents)} | output_count={len(all_chunks)} "
        f"| discarded={total_discarded} | duration={duration:.2f}s"
    )
    return all_chunks
