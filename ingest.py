# ingest.py - run once (or when policies change): chunk, embed, store in pgvector
import re
from pathlib import Path

import psycopg
from pgvector.psycopg import register_vector

from config import CHUNK_WORDS, DIM, DSN, OVERLAP_WORDS, POLICIES
from embed import embed


def chunk_words(text):
    # Fixed-size chunks with overlap. Used only for sections that are too long.
    words = text.split()
    step = CHUNK_WORDS - OVERLAP_WORDS
    chunks = []
    for start in range(0, len(words), step):
        chunks.append(" ".join(words[start:start + CHUNK_WORDS]))
        if start + CHUNK_WORDS >= len(words):
            break
    return chunks


def split_sections(text):
    # Split on markdown headings, so each section and its table stay together.
    parts = re.split(r"(?m)^(?=#{1,3} )", text)
    return [p.strip() for p in parts if p.strip()]


def chunk_document(text, title, effective):
    # Each chunk starts with its document title and effective date.
    header = f"[{title} | effective {effective}]\n"
    chunks = []
    for section in split_sections(text):
        if len(section.split()) <= CHUNK_WORDS:
            chunks.append(header + section)
        else:
            for piece in chunk_words(section):
                chunks.append(header + piece)
    return chunks


def topic_of(stem):
    # Removes a trailing year, so returns_policy_2026 and returns_policy share a topic.
    return re.sub(r"_?\d{4}$", "", stem)


def ingest():
    files = sorted(Path(POLICIES).glob("*.md"))
    if not files:
        raise SystemExit(f"no .md files in {POLICIES}")

    # 1. Split each file into chunks, with citation id, effective date and topic
    rows = []
    for f in files:
        text = f.read_text(encoding="utf-8")
        m = re.search(r"Effective(?: date)?\W*(\d{4}-\d{2}-\d{2})", text)
        effective = m.group(1) if m else "unknown"
        topic = topic_of(f.stem)
        for i, chunk in enumerate(chunk_document(text, f.stem, effective)):
            rows.append((f"{f.name}#{i}", f.name, i, chunk, effective, topic))

    # 2. Embed every chunk (the text is the 4th field)
    vectors = embed([r[3] for r in rows])

    # 3. Store. The extension must exist before register_vector can run.
    with psycopg.connect(DSN) as conn:
        conn.execute("CREATE EXTENSION IF NOT EXISTS vector")
        conn.commit()

    with psycopg.connect(DSN) as conn:
        register_vector(conn)
        conn.execute("DROP TABLE IF EXISTS chunks")
        conn.execute(f"""
            CREATE TABLE chunks (
                id        TEXT PRIMARY KEY,
                source    TEXT NOT NULL,
                chunk     INT  NOT NULL,
                text      TEXT NOT NULL,
                effective TEXT NOT NULL,
                topic     TEXT NOT NULL,
                embedding vector({DIM}) NOT NULL
            )""")
        with conn.cursor() as cur:
            for (cid, source, n, text, eff, topic), vec in zip(rows, vectors):
                cur.execute(
                    "INSERT INTO chunks (id, source, chunk, text, effective, topic, embedding) "
                    "VALUES (%s, %s, %s, %s, %s, %s, %s)",
                    (cid, source, n, text, eff, topic, vec))
        conn.commit()

    print(f"ingested {len(files)} policy files as {len(rows)} chunks")


if __name__ == "__main__":
    ingest()