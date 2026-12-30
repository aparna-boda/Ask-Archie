"""Fetch and normalise documents from corpus/sources.yaml into plain text."""

import logging
import os
import re
import time
from pathlib import Path
from urllib.parse import urlparse

import fitz
import requests
import yaml
from bs4 import BeautifulSoup
from dotenv import load_dotenv
from qdrant_client import QdrantClient
from qdrant_client.models import FieldCondition, Filter, MatchValue

BASE_DIR = Path(__file__).resolve().parent.parent
CONFIG_PATH = BASE_DIR / "config" / "config.yaml"
SOURCES_PATH = BASE_DIR / "corpus" / "sources.yaml"
LOG_PATH = BASE_DIR / "logs" / "ingestion.log"

DEFAULT_REQUEST_TIMEOUT = 30
DEFAULT_REQUEST_DELAY = 1.0
USER_AGENT = "AskArchieBot/1.0 (RAG documentation ingestion pipeline)"

STRIP_TAGS = ["script", "style", "nav", "footer", "header", "aside", "form", "noscript", "svg", "iframe"]
# Whole words only, so that "downloads" isn't taken for "ads" or "unavailable" for "nav".
STRIP_NAMES = re.compile(
    r"(?<![a-z])(?:nav(?:bar|igation)?|footer|sidebar|adverts?|ads|cookies?|banner|breadcrumbs?|menu|promo)(?![a-z])"
)


def get_logger():
    logger = logging.getLogger("ingestion.fetcher")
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


def load_sources(path=SOURCES_PATH):
    with open(path, "r") as f:
        data = yaml.safe_load(f)
    return data.get("sources", [])


def get_qdrant_client():
    load_dotenv()
    url = os.getenv("QDRANT_URL")
    api_key = os.getenv("QDRANT_API_KEY")
    if not url or not api_key:
        logger.warning("QDRANT_URL / QDRANT_API_KEY not set — skip-already-fetched check disabled")
        return None
    try:
        return QdrantClient(url=url, api_key=api_key, timeout=DEFAULT_REQUEST_TIMEOUT)
    except Exception as e:
        logger.warning(f"Could not connect to Qdrant ({e}) — skip-already-fetched check disabled")
        return None


def is_already_fetched(client, log_collection, source_url):
    if client is None:
        return False
    try:
        points, _ = client.scroll(
            collection_name=log_collection,
            scroll_filter=Filter(
                must=[
                    FieldCondition(key="source_url", match=MatchValue(value=source_url)),
                    FieldCondition(key="status", match=MatchValue(value="complete")),
                ]
            ),
            limit=1,
        )
        return len(points) > 0
    except Exception:
        # log collection likely doesn't exist yet (first run) — treat as not fetched
        return False


def strip_page_furniture(soup):
    """Remove menus, footers and similar blocks, but never the main text."""
    for tag in soup.find_all(STRIP_TAGS):
        if not tag.decomposed:  # already gone with a parent
            tag.decompose()

    page_length = len(soup.get_text(strip=True))
    for tag in soup.find_all(True):
        if tag.decomposed or tag.name in ("html", "body", "main", "article"):
            continue
        names = " ".join(tag.get("class", []))
        if tag.name in ("div", "ul"):  # ids on other tags are usually headings
            names += " " + (tag.get("id") or "")
        if not STRIP_NAMES.search(names.lower()):
            continue
        # Some sites name the main block after its menu, e.g. "content-with-sidebar".
        if len(tag.get_text(strip=True)) <= page_length / 2:
            tag.decompose()


def extract_html_content(html, url):
    soup = BeautifulSoup(html, "html.parser")

    title = None
    if soup.title and soup.title.string:
        title = soup.title.string.strip()
    if not title:
        h1 = soup.find("h1")
        if h1:
            title = h1.get_text(strip=True)
    if not title:
        path = urlparse(url).path.strip("/")
        if path:
            title = path
    if not title:
        title = "Untitled"

    strip_page_furniture(soup)

    main = soup.find("main") or soup.find("article") or soup.find("body") or soup
    text = main.get_text(separator="\n", strip=True)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text, title


def fetch_html(url, timeout=DEFAULT_REQUEST_TIMEOUT):
    resp = requests.get(url, headers={"User-Agent": USER_AGENT}, timeout=timeout)
    resp.raise_for_status()
    return extract_html_content(resp.text, url)


def fetch_pdf(url, timeout=DEFAULT_REQUEST_TIMEOUT):
    resp = requests.get(url, headers={"User-Agent": USER_AGENT}, timeout=timeout)
    resp.raise_for_status()
    with fitz.open(stream=resp.content, filetype="pdf") as pdf:
        title = (pdf.metadata or {}).get("title") or Path(url).stem
        pages_text = [page.get_text() for page in pdf]
    text = "\n\n".join(p.strip() for p in pages_text if p.strip())
    return text, (title.strip() if title else url)


def fetch_markdown(url, timeout=DEFAULT_REQUEST_TIMEOUT):
    resp = requests.get(url, headers={"User-Agent": USER_AGENT}, timeout=timeout)
    resp.raise_for_status()
    text = resp.text
    title = url
    for line in text.splitlines():
        stripped = line.strip()
        if stripped.startswith("# "):
            title = stripped.lstrip("#").strip()
            break
    return text.strip(), title


FETCHERS = {
    "html": fetch_html,
    "pdf": fetch_pdf,
    "markdown": fetch_markdown,
}


def fetch_all_sources(config_path=CONFIG_PATH, sources_path=SOURCES_PATH):
    start = time.perf_counter()
    config = load_config(config_path)
    sources = load_sources(sources_path)
    log_collection = config.get("qdrant", {}).get("log_collection", "archie-corpus-log")
    fetcher_config = config.get("fetcher", {})
    request_delay = fetcher_config.get("request_delay_seconds", DEFAULT_REQUEST_DELAY)
    request_timeout = fetcher_config.get("request_timeout_seconds", DEFAULT_REQUEST_TIMEOUT)
    client = get_qdrant_client()

    urls_total = sum(len(source.get("urls", [])) for source in sources)
    documents = []
    skipped = 0
    failed = 0

    logger.info(f"Fetch run started | sources={len(sources)} | urls={urls_total}")

    for source in sources:
        tool = source.get("tool")
        category = source.get("category")
        source_type = source.get("source_type", "html")
        fetch_fn = FETCHERS.get(source_type)

        if fetch_fn is None:
            logger.error(f"FAIL | tool={tool} | unknown source_type='{source_type}' — skipping all URLs")
            failed += len(source.get("urls", []))
            continue

        for url in source.get("urls", []):
            if is_already_fetched(client, log_collection, url):
                logger.info(f"SKIP (already fetched) | tool={tool} | url={url}")
                skipped += 1
                continue

            doc_start = time.perf_counter()
            try:
                text, title = fetch_fn(url, timeout=request_timeout)
                if not text or not text.strip():
                    raise ValueError("no text extracted")
                duration = time.perf_counter() - doc_start
                documents.append(
                    {
                        "tool": tool,
                        "category": category,
                        "source_url": url,
                        "doc_title": title,
                        "text": text,
                    }
                )
                logger.info(f"OK | tool={tool} | url={url} | chars={len(text)} | duration={duration:.2f}s")
            except Exception as e:
                duration = time.perf_counter() - doc_start
                logger.error(f"FAIL | tool={tool} | url={url} | duration={duration:.2f}s | error={e}")
                failed += 1

            if request_delay > 0:
                time.sleep(request_delay)

    total_duration = time.perf_counter() - start
    logger.info(
        f"Fetch run complete | input_count={urls_total} | output_count={len(documents)} "
        f"| skipped={skipped} | failed={failed} | duration={total_duration:.2f}s"
    )
    return documents


if __name__ == "__main__":
    fetch_all_sources()
