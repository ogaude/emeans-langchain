"""Diversity reranker for ``ContextualCompressionRetriever``."""

from __future__ import annotations

import asyncio
from collections.abc import Sequence
from typing import Literal

import numpy as np
from emeans_core import DEFAULT_GPU_THRESHOLD, EmbeddingCache, as_matrix, clamp_k, fit, l2_normalize
from langchain_core.callbacks import Callbacks
from langchain_core.documents import BaseDocumentCompressor, Document
from langchain_core.embeddings import Embeddings
from pydantic import ConfigDict, field_validator

from emeans_langchain._vectors import aget_vectors, get_vectors, with_metadata

CLUSTER_KEY = "emeans_cluster_id"
SCORE_KEY = "emeans_query_similarity"


class EMeansDiversityCompressor(BaseDocumentCompressor):
    """Cluster retrieved documents and keep the most query-relevant ones from different clusters.

    The retrieved documents are grouped into ``num_clusters`` clusters (default ``top_n``); each
    cluster contributes at most ``docs_per_cluster`` documents, its most similar to the query.
    The result holds at most ``top_n`` documents, ordered by cosine similarity to the query.

    Vectors are taken, in order, from ``metadata[metadata_embedding_key]`` (when the vector store
    returns them), from ``embedding_cache``, and otherwise from ``embeddings``.

    Example:
        .. code-block:: python

            from langchain_classic.retrievers import ContextualCompressionRetriever
            from emeans_langchain import EMeansDiversityCompressor

            retriever = ContextualCompressionRetriever(
                base_compressor=EMeansDiversityCompressor(embeddings=embeddings, top_n=4),
                base_retriever=vector_store.as_retriever(search_kwargs={"k": 20}),
            )
    """

    embeddings: Embeddings | None = None
    """Embeddings model for the query and for documents without a known vector."""
    top_n: int = 3
    """Maximum number of documents returned."""
    num_clusters: int | None = None
    """Number of clusters; ``None`` uses ``top_n``. Clamped (with a warning) to the number of documents."""
    docs_per_cluster: int = 1
    """Maximum documents kept from one cluster."""
    seed: int = 1234
    """e-means seed."""
    normalize: bool = True
    """L2-normalise embeddings before clustering (relevance is always cosine similarity)."""
    add_metadata: bool = True
    """Write ``emeans_cluster_id`` and ``emeans_query_similarity`` metadata (existing keys are kept)."""
    metadata_embedding_key: str | None = "embedding"
    """Metadata key holding a precomputed document vector; ``None`` disables the lookup."""
    embedding_cache: EmbeddingCache | None = None
    """Optional cache so that documents seen in earlier queries are not embedded again."""
    device: Literal["auto", "cpu", "gpu", "rocm", "cuda"] = "auto"
    """``"auto"`` stays on the CPU for retrieval-sized inputs (see ``gpu_threshold``). Also ``"cpu"``,
    ``"gpu"`` (any GPU torch sees), ``"rocm"`` (AMD only) or ``"cuda"``
    (any GPU for now; deprecated on AMD GPUs, use ``"gpu"``)."""
    precision: Literal["fp32", "bf16", "fp16"] = "fp32"
    """Training precision on a GPU; CPU is always FP32."""
    nepochs: float | None = None
    """e-means passes over the data; ``None``: 20 when ``n * k <= 1e7``, else 5."""
    init: Literal["auto", "k-means++", "sample"] = "auto"
    """Seeding: k-means++ (better partitions on small inputs), e-means' sampled rows, or ``"auto"``
    (k-means++ when ``n * k <= 1e7``)."""
    gpu_threshold: float = DEFAULT_GPU_THRESHOLD
    """With ``device="auto"``, use a GPU only when ``n * k`` reaches this value."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    @field_validator("top_n", "docs_per_cluster")
    @classmethod
    def _positive(cls, value: int) -> int:
        if value < 1:
            msg = f"must be >= 1, got {value}"
            raise ValueError(msg)
        return value

    @field_validator("num_clusters")
    @classmethod
    def _positive_or_none(cls, value: int | None) -> int | None:
        if value is not None and value < 1:
            msg = f"must be >= 1 or None, got {value}"
            raise ValueError(msg)
        return value

    def _query_vector(self, query: str) -> list[float] | None:
        if self.embedding_cache is None:
            return None
        return self.embedding_cache.get_many(["\x00query\x00" + query])[0]

    def _store_query(self, query: str, vector: Sequence[float]) -> None:
        if self.embedding_cache is not None:
            self.embedding_cache.put_many(["\x00query\x00" + query], [vector])

    def _require_embeddings(self) -> Embeddings:
        if self.embeddings is None:
            msg = "EMeansDiversityCompressor needs `embeddings` to embed the query"
            raise ValueError(msg)
        return self.embeddings

    def _select(self, documents: Sequence[Document], x: np.ndarray, q: Sequence[float]) -> list[Document]:
        n = len(documents)
        query = as_matrix([q])
        if query.shape[1] != x.shape[1]:
            msg = f"query embedding has dimension {query.shape[1]} but documents have {x.shape[1]}"
            raise ValueError(msg)
        unit = l2_normalize(x)
        relevance = unit @ l2_normalize(query)[0]
        if self.num_clusters is None:
            k = min(self.top_n, n)
        else:
            k = clamp_k(self.num_clusters, n, what="EMeansDiversityCompressor")
        if k == n:
            labels = np.arange(n)  # every document is its own cluster: no clustering needed
        elif k == 1:
            labels = np.zeros(n, dtype=np.int64)
        else:
            data = unit if self.normalize else np.ascontiguousarray(x, dtype=np.float32)
            labels = fit(
                data,
                k,
                spherical=self.normalize,
                seed=self.seed,
                device=self.device,
                precision=self.precision,
                nepochs=self.nepochs,
                gpu_threshold=self.gpu_threshold,
                init=self.init,
            ).labels
        # Rank inside each cluster by relevance, keep the first docs_per_cluster of each, then
        # take the top_n most relevant of those.
        order = np.lexsort((np.arange(n), -relevance))
        seen: dict[int, int] = {}
        keep: list[int] = []
        for i in order:
            cluster = int(labels[i])
            if seen.get(cluster, 0) < self.docs_per_cluster:
                seen[cluster] = seen.get(cluster, 0) + 1
                keep.append(int(i))
        keep = keep[: self.top_n]
        if not self.add_metadata:
            return [documents[i] for i in keep]
        return [
            with_metadata(
                documents[i],
                {CLUSTER_KEY: int(labels[i]), SCORE_KEY: float(relevance[i])},
                owner="EMeansDiversityCompressor",
            )
            for i in keep
        ]

    def compress_documents(
        self, documents: Sequence[Document], query: str, callbacks: Callbacks | None = None
    ) -> Sequence[Document]:
        """Return up to ``top_n`` relevant documents drawn from different clusters."""
        if not documents:
            return []
        x = get_vectors(
            documents, self.embeddings, metadata_key=self.metadata_embedding_key, cache=self.embedding_cache
        )
        q = self._query_vector(query)
        if q is None:
            q = self._require_embeddings().embed_query(query)
            self._store_query(query, q)
        return self._select(documents, x, q)

    async def acompress_documents(
        self, documents: Sequence[Document], query: str, callbacks: Callbacks | None = None
    ) -> Sequence[Document]:
        """Async version: embeds with the async methods and clusters in a worker thread."""
        if not documents:
            return []
        x = await aget_vectors(
            documents, self.embeddings, metadata_key=self.metadata_embedding_key, cache=self.embedding_cache
        )
        q = self._query_vector(query)
        if q is None:
            q = await self._require_embeddings().aembed_query(query)
            self._store_query(query, q)
        return await asyncio.to_thread(self._select, documents, x, q)
