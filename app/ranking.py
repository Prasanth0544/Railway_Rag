"""Rank fusion for exact, keyword and semantic retrieval."""
from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from langchain_core.documents import Document


def _reciprocal_rank_fusion(
    ranked_lists: list[list[Document]], k: int = 60
) -> list[Document]:
    """
    Merge multiple ranked document lists using Reciprocal Rank Fusion.
    Each doc's score = sum(1 / (k + rank)) across all lists it appears in.
    Docs found by multiple retrieval methods (vector + keyword + exact)
    get boosted to the top.
    """
    scores: dict[tuple[str, str], float] = {}
    doc_map: dict[tuple[str, str], Document] = {}

    for ranked_list in ranked_lists:
        seen = set()
        for rank, doc in enumerate(ranked_list):
            # All retrieval paths expose collection and content, even without IDs.
            doc_id = (doc.metadata.get("collection", ""), doc.page_content)
            if doc_id not in seen:
                seen.add(doc_id)
                scores[doc_id] = scores.get(doc_id, 0.0) + 1.0 / (k + rank + 1)
            # Keep the doc with the highest individual relevance_score
            existing = doc_map.get(doc_id)
            if existing is None or doc.metadata.get("relevance_score", 0) > existing.metadata.get("relevance_score", 0):
                doc_map[doc_id] = doc

    sorted_ids = sorted(scores, key=lambda x: scores[x], reverse=True)
    result = []
    for doc_id in sorted_ids:
        doc = doc_map[doc_id]
        # Inject the RRF score into metadata for transparency
        doc.metadata["rrf_score"] = round(scores[doc_id], 6)
        result.append(doc)
    return result
