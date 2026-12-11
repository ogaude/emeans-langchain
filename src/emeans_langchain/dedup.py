"""Ingest-time near-duplicate removal: e-means blocking, then a cosine check inside clusters."""

from __future__ import annotations

import asyncio
import hashlib
from collections.abc import Sequence
from typing import Any, Literal

import numpy as np
from emeans_core import (
    DEFAULT_GPU_THRESHOLD,
    DedupReport,
    DuplicateDrop,
    EmbeddingCache,
    ExternalMatches,
    ReferenceVectors,
    dedup,
    match_external,
)
from langchain_core.documents import BaseDocumentTransformer, Document
from langchain_core.embeddings import Embeddings
from langchain_core.vectorstores import VectorStore
from pydantic import BaseModel, ConfigDict, field_validator

from emeans_langchain._vectors import aget_vectors, doc_ref, get_vectors, with_metadata

__all__ = ["DedupReport", "DuplicateDrop", "EMeansDedupTransformer", "ReferenceVectors"]

CLUSTER_KEY = "emeans_cluster_id"
DUPLICATES_KEY = "emeans_duplicates"
DUPLICATE_OF_KEY = "emeans_duplicate_of"


class EMeansDedupTransformer(BaseDocumentTransformer, BaseModel):
    """Remove near-duplicate chunks before indexing.

    e-means splits the batch into clusters (blocking); inside each cluster, and in the
    ``neighbor_clusters`` nearest other clusters, a chunk is dropped when its cosine similarity
    to an earlier kept chunk is at least ``threshold``. Every drop is a verified pair at or above
    the threshold, within a rounding margin (1e-6; up to about 2e-6 at thresholds above 0.999998); a
    duplicate whose partner lands in an unprobed cluster is kept (missed), never the reverse.

    Batches of at most ``max_cluster_size`` chunks (with ``num_clusters=None``) skip clustering and
    are compared exactly.

    Example:
        .. code-block:: python

            from emeans_langchain import EMeansDedupTransformer

            dedup = EMeansDedupTransformer(embeddings=embeddings, threshold=0.92)
            unique_chunks = dedup.transform_documents(chunks)
    """

    embeddings: Embeddings | None = None
    """Embeddings model for chunks without a known vector."""
    threshold: float = 0.92
    """Cosine similarity at or above which two chunks are duplicates. Depends on the embedding model."""
    keep: Literal["first", "longest"] = "first"
    """Which chunk of a duplicate group survives: the first seen, or the longest ``page_content``."""
    mode: Literal["drop", "report"] = "drop"
    """``"drop"`` removes duplicates. ``"report"`` returns every chunk, marking proposed drops in metadata."""
    num_clusters: int | None = None
    """Blocking clusters; ``None`` uses ``round(sqrt(n))``, and no clustering at all when ``n <= max_cluster_size``."""
    max_cluster_size: int = 4096
    """Clusters larger than this are split again with e-means (up to 4 rounds)."""
    neighbor_clusters: int = 2
    """Extra nearest clusters searched for each chunk (0: own cluster only, lowest recall). Measured
    on 1M synthetic rows and on real chunks, 2 finds 95-99.4% of the exact comparison's drops
    against 91-98.8% for 1, for 3-11% more time on the synthetic rows (CPU and GPU) and no
    measurable difference on the real chunks."""
    reference: Any = None
    """Already-indexed content to check against: ``ReferenceVectors`` or a LangChain ``VectorStore``
    (queried with ``similarity_search_by_vector``; returned documents are re-embedded unless they carry
    a vector under ``metadata_embedding_key``, and the same FP32 cosine threshold applies)."""
    reference_k: int = 4
    """Neighbours fetched from a ``VectorStore`` reference per chunk."""
    normalize: bool = True
    """L2-normalise before clustering. Duplicate scores always use normalised FP32 copies."""
    add_metadata: bool = True
    """Record ``emeans_duplicates`` / ``emeans_duplicate_of`` / ``emeans_cluster_id`` (existing keys kept)."""
    metadata_embedding_key: str | None = "embedding"
    """Metadata key holding a precomputed vector; ``None`` disables the lookup."""
    embedding_cache: EmbeddingCache | None = None
    """Optional cache of embeddings keyed by text."""
    device: Literal["auto", "cpu", "gpu", "rocm", "cuda"] = "auto"
    """Where e-means trains: ``"auto"``, ``"cpu"``, ``"gpu"`` (any GPU torch sees), ``"rocm"`` (AMD only) or ``"cuda"``
    (any GPU for now; deprecated on AMD GPUs, use ``"gpu"``)."""
    precision: Literal["fp32", "bf16", "fp16"] = "fp32"
    """Training precision on a GPU (CPU is always FP32). Duplicate decisions are always
    made on FP32 vectors (in float64 near the threshold)."""
    nepochs: float | None = None
    """e-means passes over the data; ``None``: 20 when ``n * k <= 1e7``, else 5."""
    init: Literal["auto", "k-means++", "sample"] = "auto"
    """Seeding: k-means++ (better partitions on small inputs), e-means' sampled rows, or ``"auto"``
    (k-means++ when ``n * k <= 1e7``)."""
    seed: int = 1234
    """e-means seed."""
    deterministic: bool = False
    """On a GPU, request PyTorch deterministic algorithms while training."""
    gpu_threshold: float = DEFAULT_GPU_THRESHOLD
    """With ``device="auto"``, use a GPU only when ``n * k`` reaches this value."""
    block_size: int = 1024
    """Rows compared per matrix product; bounds peak memory (a few times ``block_size * 8192`` floats),
    not results. A GPU uses blocks of at least 4096 rows."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    @field_validator("threshold")
    @classmethod
    def _check_threshold(cls, value: float) -> float:
        if not -1.0 <= value <= 1.0:
            msg = f"threshold must be in [-1, 1], got {value}"
            raise ValueError(msg)
        return value

    @field_validator("max_cluster_size", "reference_k", "block_size")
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

    @field_validator("neighbor_clusters")
    @classmethod
    def _non_negative(cls, value: int) -> int:
        if value < 0:
            msg = f"must be >= 0, got {value}"
            raise ValueError(msg)
        return value

    @field_validator("reference")
    @classmethod
    def _check_reference(cls, value: Any) -> Any:
        if value is not None and not isinstance(value, (ReferenceVectors, VectorStore)):
            msg = f"reference must be ReferenceVectors, a VectorStore or None, got {type(value).__name__}"
            raise ValueError(msg)
        return value

    # ------------------------------------------------------------------ core

    def _settings(self) -> dict[str, Any]:
        """Arguments for ``emeans_core.dedup`` (a ``VectorStore`` reference is matched separately)."""
        return {
            "threshold": self.threshold,
            "keep": self.keep,
            "num_clusters": self.num_clusters,
            "max_cluster_size": self.max_cluster_size,
            "neighbor_clusters": self.neighbor_clusters,
            "reference": self.reference if isinstance(self.reference, ReferenceVectors) else None,
            "normalize": self.normalize,
            "device": self.device,
            "precision": self.precision,
            "nepochs": self.nepochs,
            "init": self.init,
            "seed": self.seed,
            "deterministic": self.deterministic,
            "gpu_threshold": self.gpu_threshold,
            "block_size": self.block_size,
        }

    def _analyse(self, lengths: np.ndarray | None, raw: np.ndarray, store_match: ExternalMatches | None) -> DedupReport:
        return dedup(raw, lengths=lengths, external=store_match, **self._settings())

    def _materialize(self, documents: Sequence[Document], report: DedupReport) -> list[Document]:
        absorbed: dict[int, list[dict[str, Any]]] = {}
        drop_of: dict[int, DuplicateDrop] = {}
        for drop in report.drops:
            drop_of[drop.index] = drop
            if drop.kept_index is not None:
                absorbed.setdefault(drop.kept_index, []).append(
                    {**doc_ref(documents[drop.index], drop.index), "score": drop.score}
                )
        indexes = report.kept if self.mode == "drop" else list(range(len(documents)))
        if not self.add_metadata:
            return [documents[i] for i in indexes]
        out = []
        for i in indexes:
            updates: dict[str, Any] = {}
            if report.backend != "none":
                updates[CLUSTER_KEY] = int(report.cluster_ids[i])
            if i in absorbed:
                updates[DUPLICATES_KEY] = absorbed[i]
            proposed = drop_of.get(i)
            if proposed is not None:
                drop = proposed
                if drop.kept_index is not None:
                    target = doc_ref(documents[drop.kept_index], drop.kept_index)
                else:
                    target = {"reference_id": drop.reference_id}
                updates[DUPLICATE_OF_KEY] = {**target, "score": drop.score}
            out.append(
                with_metadata(documents[i], updates, owner="EMeansDedupTransformer") if updates else documents[i]
            )
        return out

    # ------------------------------------------------------------------ vector-store reference

    def _store_vectors(self, docs: list[Document]) -> np.ndarray:
        return get_vectors(docs, self.embeddings, metadata_key=self.metadata_embedding_key, cache=self.embedding_cache)

    def _match_store(
        self, raw: np.ndarray, hits: list[list[Document]], vectors_of: dict[int, np.ndarray]
    ) -> ExternalMatches:
        ids = [[_hit_id(hit) for hit in found] for found in hits]
        return match_external(raw, [vectors_of[i] for i in range(len(hits))], ids, self.threshold)

    def _query_store(self, raw: np.ndarray) -> ExternalMatches:
        store: VectorStore = self.reference
        hits = [list(store.similarity_search_by_vector(row.tolist(), k=self.reference_k)) for row in raw]
        flat = [doc for found in hits for doc in found]
        vectors = self._store_vectors(flat) if flat else np.zeros((0, raw.shape[1]), dtype=np.float32)
        return self._match_store(raw, hits, _split(vectors, hits))

    async def _aquery_store(self, raw: np.ndarray) -> ExternalMatches:
        store: VectorStore = self.reference
        limit = asyncio.Semaphore(8)

        async def one(row: np.ndarray) -> list[Document]:
            async with limit:
                return list(await store.asimilarity_search_by_vector(row.tolist(), k=self.reference_k))

        hits = list(await asyncio.gather(*(one(row) for row in raw)))
        flat = [doc for found in hits for doc in found]
        vectors = (
            await aget_vectors(
                flat, self.embeddings, metadata_key=self.metadata_embedding_key, cache=self.embedding_cache
            )
            if flat
            else np.zeros((0, raw.shape[1]), dtype=np.float32)
        )
        return self._match_store(raw, hits, _split(vectors, hits))

    # ------------------------------------------------------------------ public API

    def find_duplicates(self, documents: Sequence[Document]) -> DedupReport:
        """Return the proposed drops with their scores, without changing anything."""
        if not documents:
            return DedupReport([], [], [], 0, "none")
        raw = get_vectors(
            documents, self.embeddings, metadata_key=self.metadata_embedding_key, cache=self.embedding_cache
        )
        store_match = self._query_store(raw) if isinstance(self.reference, VectorStore) else None
        return self._analyse(_lengths(documents), raw, store_match)

    def find_duplicates_vectors(self, vectors: Any, lengths: Sequence[int] | None = None) -> DedupReport:
        """Dedup a precomputed ``(n, d)`` matrix directly (no ``Document`` objects).

        Useful for large corpora. ``lengths`` (text lengths) is needed only for ``keep="longest"``.
        A ``VectorStore`` reference is not supported here; ``ReferenceVectors`` is.
        """
        if isinstance(self.reference, VectorStore):
            msg = "find_duplicates_vectors does not support a VectorStore reference; use ReferenceVectors"
            raise ValueError(msg)
        # As in 0.1.1, lengths are ignored unless keep="longest" (emeans-core checks them otherwise).
        return dedup(vectors, lengths=lengths if self.keep == "longest" else None, **self._settings())

    async def afind_duplicates(self, documents: Sequence[Document]) -> DedupReport:
        """Async ``find_duplicates``: async embedding and store calls, computation in a worker thread."""
        if not documents:
            return DedupReport([], [], [], 0, "none")
        raw = await aget_vectors(
            documents, self.embeddings, metadata_key=self.metadata_embedding_key, cache=self.embedding_cache
        )
        store_match = await self._aquery_store(raw) if isinstance(self.reference, VectorStore) else None
        return await asyncio.to_thread(self._analyse, _lengths(documents), raw, store_match)

    def transform_documents(self, documents: Sequence[Document], **kwargs: Any) -> Sequence[Document]:
        """Drop near-duplicates (or, with ``mode="report"``, mark them)."""
        if not documents:
            return []
        return self._materialize(documents, self.find_duplicates(documents))

    async def atransform_documents(self, documents: Sequence[Document], **kwargs: Any) -> Sequence[Document]:
        """Async version of ``transform_documents``."""
        if not documents:
            return []
        return self._materialize(documents, await self.afind_duplicates(documents))


def _lengths(documents: Sequence[Document]) -> np.ndarray:
    return np.array([len(doc.page_content) for doc in documents], dtype=np.int64)


def _split(vectors: np.ndarray, hits: list[list[Document]]) -> dict[int, np.ndarray]:
    out: dict[int, np.ndarray] = {}
    start = 0
    for i, found in enumerate(hits):
        out[i] = vectors[start : start + len(found)]
        start += len(found)
    return out


def _hit_id(hit: Document) -> str:
    """Absorber id of a store hit: its id, else its ``source``, else a hash of its text."""
    return (
        hit.id
        or (str(hit.metadata["source"]) if "source" in hit.metadata else None)
        or "sha256:" + hashlib.sha256(hit.page_content.encode()).hexdigest()[:16]
    )
