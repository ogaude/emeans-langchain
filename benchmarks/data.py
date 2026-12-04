"""Benchmark input: a real chunked corpus (the synthetic generator moved to emeans-core).

Real corpus: 16 public-domain Project Gutenberg books (the same list as emeans-dify's real set),
chunked twice the way a re-ingest would: a base pass of 800-character windows, then a second
pass over a random 25% of positions with the window shifted by 0-400 characters. Shifted chunks
overlap their base chunk by 50-100%, which gives real near-duplicates with a ground truth taken
from character spans, not from the embeddings. Texts are downloaded on first use into
``benchmarks/data/`` (git-ignored) and checked against their SHA-256 on later runs; embeddings
use ``BAAI/bge-small-en-v1.5`` (MIT) through fastembed (Apache-2.0), on CPU.

Why this corpus: it is public domain, small enough to embed on a CPU, and it reproduces the
duplicate pattern this transformer targets (overlapping chunks of the same document), with
labels independent of the model.
"""

from __future__ import annotations

import hashlib
import json
import re
import time
import urllib.request
from dataclasses import dataclass
from pathlib import Path

import numpy as np

DATA = Path(__file__).parent / "data"
BOOKS = (1342, 11, 84, 2701, 98, 1661, 74, 345, 1232, 174, 1400, 120, 2600, 1260, 76, 158)
URLS = (
    "https://www.gutenberg.org/cache/epub/{id}/pg{id}.txt",
    "https://gutenberg.pglaf.org/cache/epub/{id}/pg{id}.txt",  # official mirror
)
WINDOW = 800
REINGEST_FRACTION = 0.25
MAX_SHIFT = 400
DUPLICATE_OVERLAP = 0.8
"""A shifted chunk counts as a true duplicate of its base chunk when they share >= 80% of their text."""
MODEL = "BAAI/bge-small-en-v1.5"
_START = re.compile(r"\*\*\* ?START OF .*?\*\*\*", re.IGNORECASE | re.DOTALL)
_END = re.compile(r"\*\*\* ?END OF .*", re.IGNORECASE | re.DOTALL)


# ---------------------------------------------------------------- real corpus


@dataclass
class Corpus:
    texts: list[str]
    book: np.ndarray
    start: np.ndarray
    end: np.ndarray
    x: np.ndarray
    source: dict[str, object]


def _download(book: int) -> str:
    DATA.mkdir(parents=True, exist_ok=True)
    path = DATA / f"pg{book}.txt"
    if path.exists():
        return path.read_text(encoding="utf-8", errors="replace")
    errors: list[str] = []
    for attempt in range(3):
        for url in URLS:
            request = urllib.request.Request(url.format(id=book), headers={"User-Agent": "emeans-langchain-benchmark"})
            try:
                with urllib.request.urlopen(request, timeout=60) as response:
                    path.write_bytes(response.read())
                return path.read_text(encoding="utf-8", errors="replace")
            except OSError as error:
                errors.append(f"{url.format(id=book)}: {error}")
        time.sleep(2 * (attempt + 1))
    msg = f"could not download book {book}: {errors[-2:]}"
    raise RuntimeError(msg)


def _body(text: str) -> str:
    text = text.replace("\r\n", "\n")
    m = _START.search(text)
    if m:
        text = text[m.end() :]
    text = _END.sub("", text, count=1)
    return " ".join(text.split())


def corpus(seed: int = 1234, books: tuple[int, ...] = BOOKS) -> Corpus:
    """Download, chunk and embed the corpus (cached under ``benchmarks/data``)."""
    rng = np.random.default_rng(seed)
    texts: list[str] = []
    book_of: list[int] = []
    starts: list[int] = []
    ends: list[int] = []
    digests: dict[str, str] = {}
    for book in books:
        raw = _download(book)
        digests[str(book)] = hashlib.sha256(raw.encode()).hexdigest()
        body = _body(raw)
        positions = list(range(0, max(1, len(body) - WINDOW), WINDOW))
        for p in positions:
            texts.append(body[p : p + WINDOW])
            book_of.append(book)
            starts.append(p)
            ends.append(min(len(body), p + WINDOW))
        chosen = rng.choice(len(positions), int(len(positions) * REINGEST_FRACTION), replace=False)
        for i in sorted(chosen.tolist()):
            p = positions[i] + int(rng.integers(0, MAX_SHIFT + 1))
            texts.append(body[p : p + WINDOW])
            book_of.append(book)
            starts.append(p)
            ends.append(min(len(body), p + WINDOW))
    order = rng.permutation(len(texts))  # ingest order: re-ingested chunks are mixed in
    texts = [texts[i] for i in order]
    book = np.asarray(book_of)[order]
    start = np.asarray(starts)[order]
    end = np.asarray(ends)[order]
    key = hashlib.sha256(json.dumps([MODEL, seed, books, digests], sort_keys=True).encode()).hexdigest()[:16]
    cache = DATA / f"embeddings-{key}.npy"
    if cache.exists():
        x = np.load(cache)
    else:
        from fastembed import TextEmbedding

        model = TextEmbedding(MODEL)
        x = np.asarray(list(model.embed(texts, batch_size=64)), dtype=np.float32)
        np.save(cache, x)
    source = {
        "name": "Project Gutenberg (public domain), re-chunked with shifted windows",
        "books": list(books),
        "sha256": digests,
        "window_chars": WINDOW,
        "reingest_fraction": REINGEST_FRACTION,
        "max_shift_chars": MAX_SHIFT,
        "duplicate_overlap": DUPLICATE_OVERLAP,
        "embedding_model": MODEL,
        "n_chunks": len(texts),
    }
    return Corpus(texts, book, start, end, x, source)


def overlap_ratio(c: Corpus, i: int, j: int) -> float:
    """Shared characters of chunks i and j over the shorter chunk (0 across books)."""
    if c.book[i] != c.book[j]:
        return 0.0
    shared = min(c.end[i], c.end[j]) - max(c.start[i], c.start[j])
    return max(0.0, shared / max(1, min(c.end[i] - c.start[i], c.end[j] - c.start[j])))


def true_duplicates(c: Corpus) -> set[int]:
    """Rows that have an earlier row (ingest order) sharing >= DUPLICATE_OVERLAP of their text."""
    out: set[int] = set()
    by_book: dict[int, list[int]] = {}
    for i in range(len(c.texts)):
        by_book.setdefault(int(c.book[i]), []).append(i)
    for rows in by_book.values():
        rows_sorted = sorted(rows, key=lambda r: c.start[r])
        for a, i in enumerate(rows_sorted):
            for j in rows_sorted[a + 1 : a + 4]:
                if c.start[j] - c.start[i] > WINDOW:
                    break
                if overlap_ratio(c, i, j) >= DUPLICATE_OVERLAP:
                    out.add(max(i, j))  # the later one in ingest order is the redundant copy
    return out
