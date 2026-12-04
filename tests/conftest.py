from __future__ import annotations

import hashlib
import threading

import emeans_core
import numpy as np
import pytest
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings


class KeyedEmbeddings(Embeddings):
    """Deterministic fake embeddings: a lookup table, else a hash-seeded random vector."""

    def __init__(self, table: dict[str, list[float]] | None = None, dim: int = 16) -> None:
        self.table = dict(table or {})
        self.dim = dim if not self.table else len(next(iter(self.table.values())))
        self.document_calls = 0
        self.embedded_texts = 0
        self.query_calls = 0
        self.async_calls = 0
        self.threads: set[int] = set()

    def _vector(self, text: str) -> list[float]:
        if text in self.table:
            return list(self.table[text])
        seed = int.from_bytes(hashlib.sha256(text.encode()).digest()[:8], "little")
        return np.random.default_rng(seed).standard_normal(self.dim).astype(np.float32).tolist()

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        self.document_calls += 1
        self.embedded_texts += len(texts)
        self.threads.add(threading.get_ident())
        return [self._vector(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        self.query_calls += 1
        return self._vector(text)

    async def aembed_documents(self, texts: list[str]) -> list[list[float]]:
        self.async_calls += 1
        self.embedded_texts += len(texts)
        return [self._vector(t) for t in texts]

    async def aembed_query(self, text: str) -> list[float]:
        self.async_calls += 1
        return self._vector(text)


def blobs(n_clusters: int, per: int, dim: int = 16, spread: float = 0.05, seed: int = 0) -> np.ndarray:
    """Well-separated unit-norm clusters, rows grouped by cluster."""
    rng = np.random.default_rng(seed)
    centers = rng.standard_normal((n_clusters, dim))
    centers /= np.linalg.norm(centers, axis=1, keepdims=True)
    x = np.repeat(centers, per, axis=0) + spread * rng.standard_normal((n_clusters * per, dim))
    return (x / np.linalg.norm(x, axis=1, keepdims=True)).astype(np.float32)


def make_docs(x: np.ndarray, prefix: str = "doc") -> tuple[list[Document], KeyedEmbeddings]:
    texts = [f"{prefix}-{i}" for i in range(len(x))]
    emb = KeyedEmbeddings({t: v.tolist() for t, v in zip(texts, x)})
    return [Document(page_content=t, metadata={"source": f"s{i}"}, id=f"id-{i}") for i, t in enumerate(texts)], emb


@pytest.fixture(autouse=True)
def _fresh_backend() -> None:
    emeans_core.reset_backend_cache()


def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    """Tests marked ``gpu`` skip themselves when no GPU is visible to torch (or torch is missing)."""
    if not any("gpu" in item.keywords for item in items) or emeans_core.backend_info()["gpu_available"]:
        return
    skip = pytest.mark.skip(reason="no GPU visible to torch")
    for item in items:
        if "gpu" in item.keywords:
            item.add_marker(skip)
