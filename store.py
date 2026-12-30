"""Where the search index lives: Qdrant's cloud, or a folder on this computer."""

import atexit
import os
from functools import lru_cache
from pathlib import Path

from dotenv import load_dotenv

LOCAL_INDEX = Path(__file__).resolve().parent / ".archie-index"
TIMEOUT = 60


@lru_cache(maxsize=1)
def get_qdrant_client():
    """Use the cloud when its URL and key are set, otherwise the local folder.

    Cached, because a local folder can be opened only once at a time.
    """
    from qdrant_client import QdrantClient  # heavy import, deferred

    load_dotenv()
    url, api_key = os.getenv("QDRANT_URL"), os.getenv("QDRANT_API_KEY")
    if url and api_key:
        return QdrantClient(url=url, api_key=api_key, timeout=TIMEOUT)
    if url or api_key:
        raise RuntimeError("Set both QDRANT_URL and QDRANT_API_KEY, or neither to use a local index.")
    try:
        client = QdrantClient(path=str(LOCAL_INDEX))
    except RuntimeError as exc:
        raise RuntimeError(
            "The local index is already open. Close the other Archie window or terminal first."
        ) from exc
    atexit.register(client.close)  # otherwise it complains while Python shuts down
    return client
