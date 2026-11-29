import torch
import clip
from dataclasses import dataclass, field

from queryParser import PEOPLE, create_where_arg, get_text_for_clip, parse_query

# Filters that depend on the classifier's predicted occasion. If the prediction
# is wrong, these can hide the right segment, so they're the ones relaxed first.
_OCCASION_KEYS = {"occasion_pred", "found_birthday"}
_NAME_TO_SLUG = {p["name"]: slug for slug, p in PEOPLE.items()}


@dataclass
class SearchResult:
    hits: list = field(default_factory=list)   # [{"id", "score", "metadata"}], best first
    notes: list = field(default_factory=list)  # how the query was interpreted
    clip_text: str = ""                        # exact text sent to CLIP
    relaxed: bool = False                      # True if the occasion filter was dropped


def _run(collection, embedding, filters, k):
    where = create_where_arg(filters)
    res = collection.query(query_embeddings=[embedding], n_results=k,
                           where=where,
                           include=["metadatas", "distances"])
    # Return the k results for the first query 
    return [{"id": i, "score": 1 - d, "metadata": m}     # cosine distance -> similarity
            for i, d, m in zip(res["ids"][0], res["distances"][0], res["metadatas"][0])]


def _relax(filters):
    """Drop occasion-based filters. "Andrew's birthday" keeps the person:
    found_birthday=Andrew Pohl becomes has_andrew_pohl=True."""
    relaxed = []
    for f in filters:
        if "found_birthday" in f:
            relaxed.append({f"has_{_NAME_TO_SLUG[f['found_birthday']]}": True})
        elif not _OCCASION_KEYS & f.keys():
            relaxed.append(f)
    return relaxed


def search(collection, query, encode_text, k=15, min_results=1):
    parsed = parse_query(query)                     # 1. filters + leftover text
    clip_text = get_text_for_clip(parsed)               # 2. text for CLIP (with fallback)
    embedding = encode_text(clip_text)              # 3. CLIP text vector, shape (512,)

    hits = _run(collection, embedding, parsed.filters, k)   # 4. filter, then rank
    result = SearchResult(hits=hits, notes=list(parsed.notes), clip_text=clip_text)

    # A wrong occasion prediction can hide the right segment completely.
    # If too few results came back, retry without the occasion filters.
    relaxed_filters = _relax(parsed.filters)
    if len(hits) < min_results and relaxed_filters != parsed.filters:
        result.hits = _run(collection, embedding, relaxed_filters, k)
        result.relaxed = True
        result.notes.append("no exact occasion match; showing closest results without it")
    return result