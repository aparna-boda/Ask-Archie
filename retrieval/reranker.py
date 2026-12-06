"""Cross-encoder reranking of search candidates (FR-4, step 3).

The bi-encoder search scores query and chunk independently; the cross-encoder
reads each (query, chunk) pair together, which is slower but far more precise.
Running it over only the top-20 candidates gives both speed and accuracy.
"""

import logging
from functools import lru_cache

logger = logging.getLogger("retrieval.reranker")


@lru_cache(maxsize=1)
def get_reranker(model_name):
    from sentence_transformers import CrossEncoder  # heavy import, deferred

    return CrossEncoder(model_name, device="cpu")


def rerank(query, candidates, config=None, model=None):
    """Return the `reranked_top_k` candidates ordered by cross-encoder score.

    Each returned dict gains a `rerank_score` key. `model` is injectable for
    tests; it must expose `predict(list_of_pairs) -> list_of_scores`.
    """
    if not candidates:
        return []

    config = config or {}
    top_k = config.get("retrieval", {}).get("reranked_top_k", 5)
    model_name = config.get("reranker", {}).get("model_name", "cross-encoder/ms-marco-MiniLM-L-6-v2")
    model = model or get_reranker(model_name)

    pairs = [(query, c.get("text") or "") for c in candidates]
    scores = model.predict(pairs)

    ranked = [dict(c, rerank_score=float(s)) for c, s in zip(candidates, scores)]
    ranked.sort(key=lambda c: c["rerank_score"], reverse=True)

    logger.info("rerank | candidates=%d | kept=%d", len(candidates), min(top_k, len(ranked)))
    return ranked[:top_k]
