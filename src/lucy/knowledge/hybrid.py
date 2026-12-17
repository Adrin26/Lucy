"""Hybrid search helpers: keyword search (BM25) and rank fusion (RRF).

Vector search finds MEANING ("car maintenance" finds "service the Myvi").
Keyword search finds EXACT WORDS (a plate number, a name, an error code) that
embeddings often blur. Hybrid search runs both and merges the rankings.
"""

import re

from rank_bm25 import BM25Okapi

# Words too common to help a keyword search.
_STOPWORDS_TEXT = """
a an and are as at be by do does did for from had has have how i in is it its me my
of on or our s so that the their them they this to was we what when where which who
why will with you your can could should would about tell show find give
"""
STOPWORDS = frozenset(_STOPWORDS_TEXT.split())


def tokenize(text: str) -> list[str]:
    return [w for w in re.findall(r"\w+", text.lower()) if w not in STOPWORDS]


# A chunk must contain at least this share of the query's key words to count as a
# keyword match. One shared word ("cup" in "World Cup" vs "1 cup rice") is noise.
MIN_TERM_COVERAGE = 0.6


def bm25_rank(
    query: str, texts: list[str], top_n: int = 10, min_coverage: float = MIN_TERM_COVERAGE
) -> list[tuple[int, float]]:
    """(index, BM25 score) of texts that contain most of the query's key words."""
    terms = set(tokenize(query))
    if not terms or not texts:
        return []
    docs = [tokenize(t) for t in texts]
    scores = BM25Okapi(docs).get_scores(list(terms))
    hits = []
    for i, words in enumerate(docs):
        coverage = len(terms & set(words)) / len(terms)
        if coverage >= min_coverage:
            hits.append((i, float(scores[i]), coverage))
    # Best coverage first, then BM25 score (which also rewards rare words).
    hits.sort(key=lambda h: (h[2], h[1]), reverse=True)
    return [(i, s) for i, s, _ in hits[:top_n]]


def reciprocal_rank_fusion(rankings: list[list[str]], k: int = 60) -> dict[str, float]:
    """Merge ranked id lists. Each list gives 1 / (k + rank) to each id.

    Uses only RANK, not raw scores, so it can mix BM25 scores (0..∞) with cosine
    similarity (0..1) without any tuning. k=60 is the value from the original paper.
    """
    fused: dict[str, float] = {}
    for ranking in rankings:
        for rank, doc_id in enumerate(ranking, 1):
            fused[doc_id] = fused.get(doc_id, 0.0) + 1.0 / (k + rank)
    return fused
