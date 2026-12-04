"""Embedding lookup, validation and normalisation shared by every component."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings

from emeans_langchain._backend import warn_once
from emeans_langchain.cache import EmbeddingCache

STATE_KEY = "embedded_doc"
"""Key used by langchain-community's stateful documents (EmbeddingsRedundantFilter and friends)."""


def _numeric_vector(value: Any) -> bool:
    if isinstance(value, np.ndarray):
        return value.ndim == 1 and value.size > 0 and np.issubdtype(value.dtype, np.number)
    if isinstance(value, (list, tuple)) and value:
        return all(isinstance(v, (int, float, np.number)) and not isinstance(v, bool) for v in value)
    return False


def _known_vector(doc: Document, metadata_key: str | None) -> Any | None:
    state = getattr(doc, "state", None)
    if isinstance(state, dict) and _numeric_vector(state.get(STATE_KEY)):
        return state[STATE_KEY]
    if metadata_key is not None and _numeric_vector(doc.metadata.get(metadata_key)):
        return doc.metadata[metadata_key]
    return None


def _plan(
    documents: Sequence[Document], metadata_key: str | None, cache: EmbeddingCache | None
) -> tuple[list[Any | None], list[int]]:
    vectors: list[Any | None] = [_known_vector(doc, metadata_key) for doc in documents]
    missing = [i for i, v in enumerate(vectors) if v is None]
    if missing and cache is not None:
        cached = cache.get_many([documents[i].page_content for i in missing])
        for i, vector in zip(missing, cached, strict=True):
            vectors[i] = vector
        missing = [i for i in missing if vectors[i] is None]
    return vectors, missing


def _fill(
    documents: Sequence[Document],
    vectors: list[Any | None],
    missing: list[int],
    computed: Sequence[Sequence[float]],
    cache: EmbeddingCache | None,
) -> None:
    if len(computed) != len(missing):
        msg = f"the embeddings model returned {len(computed)} vectors for {len(missing)} texts"
        raise ValueError(msg)
    for i, vector in zip(missing, computed, strict=True):
        vectors[i] = vector
        state = getattr(documents[i], "state", None)
        if isinstance(state, dict):  # same reuse contract as langchain-community's stateful documents
            state[STATE_KEY] = vector
    if cache is not None and missing:
        cache.put_many([documents[i].page_content for i in missing], computed)


def _require_embeddings(embeddings: Embeddings | None, count: int) -> Embeddings:
    if embeddings is None:
        msg = f"{count} document(s) have no embedding in metadata or cache, and no `embeddings` model was given"
        raise ValueError(msg)
    return embeddings


def get_vectors(
    documents: Sequence[Document],
    embeddings: Embeddings | None,
    *,
    metadata_key: str | None = "embedding",
    cache: EmbeddingCache | None = None,
) -> np.ndarray:
    """Return a float32 ``(n, d)`` matrix, embedding only what is not already known."""
    vectors, missing = _plan(documents, metadata_key, cache)
    if missing:
        model = _require_embeddings(embeddings, len(missing))
        computed = model.embed_documents([documents[i].page_content for i in missing])
        _fill(documents, vectors, missing, computed, cache)
    return as_matrix(vectors)


async def aget_vectors(
    documents: Sequence[Document],
    embeddings: Embeddings | None,
    *,
    metadata_key: str | None = "embedding",
    cache: EmbeddingCache | None = None,
) -> np.ndarray:
    """Async ``get_vectors``: uses ``aembed_documents``."""
    vectors, missing = _plan(documents, metadata_key, cache)
    if missing:
        model = _require_embeddings(embeddings, len(missing))
        computed = await model.aembed_documents([documents[i].page_content for i in missing])
        _fill(documents, vectors, missing, computed, cache)
    return as_matrix(vectors)


def as_matrix(vectors: Sequence[Any]) -> np.ndarray:
    """Stack vectors into float32, raising a clear error for mixed dimensions or non-finite values."""
    if len(vectors) == 0:
        return np.zeros((0, 0), dtype=np.float32)
    dims = {len(v) for v in vectors}
    if len(dims) > 1:
        msg = f"mixed embedding dimensions: {sorted(dims)}; every document must use the same embedding model"
        raise ValueError(msg)
    x = np.asarray(vectors, dtype=np.float32)
    if x.ndim != 2 or x.shape[1] == 0:
        msg = f"embeddings must be non-empty 1-D vectors, got array of shape {x.shape}"
        raise ValueError(msg)
    bad = np.concatenate(
        [c0 + np.flatnonzero(~np.isfinite(x[c0 : c0 + _CHUNK]).all(axis=1)) for c0 in range(0, len(x), _CHUNK)]
    )
    if bad.size:
        msg = f"embeddings contain NaN or infinite values at document index(es) {bad[:10].tolist()}"
        raise ValueError(msg)
    return x


_CHUNK = 16384
"""Rows per step of the whole-matrix passes: their temporaries stay small (a 1M x 1024 matrix is
4 GB; whole-matrix temporaries would need several times that)."""


def l2_normalize(x: np.ndarray) -> np.ndarray:
    """Return unit-norm FP32 rows; all-zero rows raise ``ValueError`` (they have no direction).

    Rows go ``_CHUNK`` at a time into one output array; each row's arithmetic does not depend on
    the chunking."""
    x = np.asarray(x, dtype=np.float32)
    out = np.empty(x.shape, dtype=np.float32)
    zero: list[np.ndarray] = []
    for c0 in range(0, len(x), _CHUNK):
        rows = x[c0 : c0 + _CHUNK]
        # Scale by the max first so that very large or tiny values do not overflow or underflow.
        peak = np.max(np.abs(rows), axis=1, keepdims=True)
        is_zero = peak[:, 0] == 0
        if is_zero.any():
            zero.append(c0 + np.flatnonzero(is_zero))
            continue
        scaled = rows / peak
        out[c0 : c0 + len(rows)] = scaled / np.linalg.norm(scaled, axis=1, keepdims=True)
    if zero:
        idx = np.concatenate(zero)
        msg = f"all-zero embedding(s) at document index(es) {idx[:10].tolist()}: they have no direction to compare"
        raise ValueError(msg)
    return out


def prepare(x: np.ndarray, normalize: bool) -> np.ndarray:
    """Normalised copy when ``normalize``; otherwise reject all-zero rows only when clustering needs a direction."""
    if normalize:
        return l2_normalize(x)
    return np.ascontiguousarray(x, dtype=np.float32)


def clamp_k(k: int, n: int, *, what: str) -> int:
    """Clamp ``k`` to ``n`` with a warning (used everywhere except the drop-in filter)."""
    if k > n:
        warn_once(f"clamp:{what}", "%s: k=%d is larger than the %d documents; using k=%d", what, k, n, n)
        return n
    return k


def doc_ref(doc: Document, index: int) -> dict[str, Any]:
    """Identify a document in provenance metadata: id and/or source when present, plus its batch index."""
    ref: dict[str, Any] = {"index": index}
    if getattr(doc, "id", None):
        ref["id"] = doc.id
    source = doc.metadata.get("source")
    if isinstance(source, (str, int)):
        ref["source"] = source
    return ref


def with_metadata(doc: Document, updates: dict[str, Any], *, owner: str) -> Document:
    """Copy ``doc`` with ``updates`` added to its metadata, never overwriting existing keys."""
    clash = [key for key in updates if key in doc.metadata]
    if clash:
        warn_once(
            f"clash:{owner}:{','.join(clash)}",
            "%s: metadata key(s) %s already present on a document; existing values are kept",
            owner,
            clash,
        )
    new = {**doc.metadata, **{k: v for k, v in updates.items() if k not in doc.metadata}}
    return doc.model_copy(update={"metadata": new})
