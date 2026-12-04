"""Embedding lookup and document metadata helpers shared by every component.

Matrix conversion and normalisation come from emeans-core."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
from emeans_core import EmbeddingCache, as_matrix, warn_once
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings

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
