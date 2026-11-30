# search.py - one search for desk.py and evaluate_retrieval.py
# mode: "vector" (meaning only), "keyword" (word match only), "hybrid" (both, merged)
import re

import psycopg
from pgvector.psycopg import register_vector
from rank_bm25 import BM25Okapi

from config import DSN
from embed import embed

POOL = 10       # candidates taken from each ranking before merging
RRF_K = 60      # standard constant for reciprocal rank fusion
PAST_WORDS = re.compile(r"\b(before|under|previous|old|earlier|prior)\b|\b(19|20)\d{2}\b", re.IGNORECASE)
TOKEN = re.compile(r"[a-z0-9]+(?:-[a-z0-9]+)*")   # keeps codes like ms-vlv0200 whole


def tokenize(text):
    return TOKEN.findall(text.lower())


def current_only_clause(question, use_filter):
    # Keep only the newest version of each topic, unless the question asks about an older policy.
    if use_filter and not PAST_WORDS.search(question):
        return ("WHERE effective = (SELECT max(c2.effective) FROM chunks c2 "
                "WHERE c2.topic = chunks.topic)")
    return ""


def hybrid_search(question, k, use_filter, mode):
    where = current_only_clause(question, use_filter)

    with psycopg.connect(DSN) as conn:
        register_vector(conn)
        pool = conn.execute(f"SELECT id, text FROM chunks {where}").fetchall()
        text_of = {cid: text for cid, text in pool}

        rankings = []

        # Ranking 1: meaning (vector distance)
        if mode in ("vector", "hybrid"):
            qvec = embed([question])[0]
            rows = conn.execute(
                f"SELECT id FROM chunks {where} ORDER BY embedding <=> %s::vector LIMIT %s",
                (qvec, POOL)).fetchall()
            rankings.append([r[0] for r in rows])

    # Ranking 2: keywords (BM25 word match)
    if mode in ("keyword", "hybrid"):
        ids = list(text_of)
        bm25 = BM25Okapi([tokenize(text_of[i]) for i in ids])
        scores = bm25.get_scores(tokenize(question))
        ranked = sorted(zip(ids, scores), key=lambda x: -x[1])
        rankings.append([cid for cid, s in ranked[:POOL] if s > 0])

    # Merge: a chunk scores well if it ranks high in either list
    fused = {}
    for ranking in rankings:
        for rank, cid in enumerate(ranking, start=1):
            fused[cid] = fused.get(cid, 0.0) + 1 / (RRF_K + rank)

    best = sorted(fused, key=lambda cid: -fused[cid])[:k]
    return [(cid, text_of[cid]) for cid in best]