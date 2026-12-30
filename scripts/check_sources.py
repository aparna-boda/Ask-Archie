"""Open every page in corpus/sources.yaml with Archie's own fetcher. Needs no keys or models.

Exits with 1 if a page fails or has almost no text, for example because it only redirects.
Usage: python scripts/check_sources.py ["Apache Spark" ...]
"""

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from ingestion.chunker import chunk_documents  # noqa: E402
from ingestion.fetcher import FETCHERS, load_sources  # noqa: E402

MIN_CHARS = 1000


def check(sources, fetchers=FETCHERS, delay=0.5):
    """Return (documents, problems) for the given sources."""
    documents, problems = [], []
    for source in sources:
        for url in source["urls"]:
            try:
                text, title = fetchers[source["source_type"]](url)
            except Exception as exc:
                problems.append(f"FAILED {url}: {exc}")
                continue
            finally:
                time.sleep(delay)
            if len(text) < MIN_CHARS:
                problems.append(f"SHORT {url}: only {len(text)} characters")
            documents.append({
                "tool": source["tool"], "category": source["category"],
                "source_url": url, "doc_title": title, "text": text,
            })
    return documents, problems


def main(names):
    sources = [s for s in load_sources() if not names or s["tool"] in names]
    documents, problems = check(sources)
    chunks = chunk_documents(documents)
    for source in sources:
        pages = sum(d["tool"] == source["tool"] for d in documents)
        count = sum(c["tool"] == source["tool"] for c in chunks)
        print(f"{source['tool']}: {pages} of {len(source['urls'])} pages, {count} chunks")
    print(f"Total: {len(documents)} pages, {len(chunks)} chunks")
    print("\n".join(problems) or "Every page has text.")
    return 1 if problems or not documents else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
