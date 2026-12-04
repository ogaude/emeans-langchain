"""Ingest-time near-duplicate removal: e-means blocking, then an FP32 cosine check inside clusters."""

from __future__ import annotations

import asyncio
import hashlib
import math
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any, Literal

import numpy as np
from langchain_core.documents import BaseDocumentTransformer, Document
from langchain_core.embeddings import Embeddings
from langchain_core.vectorstores import VectorStore
from pydantic import BaseModel, ConfigDict, field_validator

from emeans_langchain import _backend
from emeans_langchain._dedup_core import KEPT, decode_ref, leader_dedup
from emeans_langchain._vectors import (
    aget_vectors,
    as_matrix,
    clamp_k,
    doc_ref,
    get_vectors,
    l2_normalize,
    with_metadata,
)
from emeans_langchain.cache import EmbeddingCache

CLUSTER_KEY = "emeans_cluster_id"
DUPLICATES_KEY = "emeans_duplicates"
DUPLICATE_OF_KEY = "emeans_duplicate_of"

_MAX_RESPLIT_ROUNDS = 4


@dataclass
class ReferenceVectors:
    """Vectors already indexed, to check new documents against (incremental ingestion).

    Args:
        vectors: ``(m, d)`` array-like of embeddings from the same model as the new documents.
        ids: One identifier per vector, reported as the absorber of a dropped document.
    """

    vectors: Any
    ids: Sequence[str]

    def matrix(self) -> np.ndarray:
        vectors = np.asarray(self.vectors, dtype=np.float32)
        count = 0 if vectors.size == 0 else (len(vectors) if vectors.ndim == 2 else -1)
        if count != len(self.ids):
            msg = f"ReferenceVectors: {count if count >= 0 else 'malformed'} vectors but {len(self.ids)} ids"
            raise ValueError(msg)
        x = as_matrix(list(vectors)) if count else np.zeros((0, 0), dtype=np.float32)
        if len(x) != len(self.ids):
            msg = f"ReferenceVectors: {len(x)} vectors but {len(self.ids)} ids"
            raise ValueError(msg)
        return x


@dataclass(frozen=True)
class DuplicateDrop:
    """One proposed drop: document ``index`` duplicates a kept document or a reference entry."""

    index: int
    score: float
    """FP32 cosine similarity to the absorber."""
    kept_index: int | None = None
    """Index of the kept input document that absorbs it, or ``None`` for a reference match."""
    reference_id: str | None = None
    """Id of the reference entry that absorbs it, or ``None`` for an in-batch match."""


@dataclass
class DedupReport:
    """What ``EMeansDedupTransformer`` keeps and drops, with similarity scores."""

    kept: list[int]
    drops: list[DuplicateDrop]
    cluster_ids: list[int]
    num_clusters: int
    backend: str
    info: dict[str, Any] = field(default_factory=dict)


class EMeansDedupTransformer(BaseDocumentTransformer, BaseModel):
    """Remove near-duplicate chunks before indexing.

    e-means splits the batch into clusters (blocking); inside each cluster, and in the
    ``neighbor_clusters`` nearest other clusters, a chunk is dropped when its FP32 cosine similarity
    to an earlier kept chunk is at least ``threshold``. Every drop is a verified pair above the
    threshold; a duplicate whose partner lands in an unprobed cluster is kept (missed), never the reverse.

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
    device: Literal["auto", "cpu", "cuda"] = "auto"
    """Where e-means trains: ``"cpu"``, ``"cuda"`` (any torch GPU, ROCm included) or ``"auto"``."""
    precision: Literal["fp32", "bf16", "fp16"] = "fp32"
    """Training precision on a GPU (CPU is always FP32). Duplicate decisions are always FP32."""
    nepochs: float | None = None
    """e-means passes over the data; ``None``: 20 when ``n * k <= 1e7``, else 5."""
    init: Literal["auto", "k-means++", "sample"] = "auto"
    """Seeding: k-means++ (better partitions on small inputs), e-means' sampled rows, or ``"auto"``
    (k-means++ when ``n * k <= 1e7``)."""
    seed: int = 1234
    """e-means seed."""
    deterministic: bool = False
    """On a GPU, request PyTorch deterministic algorithms while training."""
    gpu_threshold: float = _backend.DEFAULT_GPU_THRESHOLD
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

    # ------------------------------------------------------------------ blocking

    def _fit(self, data: np.ndarray, k: int, seed: int) -> _backend.FitOutput:
        return _backend.fit(
            data,
            k,
            spherical=self.normalize,
            seed=seed,
            device=self.device,
            precision=self.precision,
            nepochs=self.nepochs,
            deterministic=self.deterministic,
            gpu_threshold=self.gpu_threshold,
            init=self.init,
        )

    def _block(
        self, unit: np.ndarray, raw: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, str, dict[str, Any]]:
        """Return own-cluster labels, unit centroids, clustering-space centroids, backend name and info."""
        n, _d = unit.shape
        if self.num_clusters is None and n <= self.max_cluster_size:
            mean = unit.mean(axis=0, keepdims=True)
            return np.zeros(n, dtype=np.int64), mean, mean, "none", {"exact": True}
        data = unit if self.normalize else raw
        k = self.num_clusters if self.num_clusters is not None else max(1, round(math.sqrt(n)))
        k = clamp_k(k, n, what="EMeansDedupTransformer")
        if k == 1:
            labels = np.zeros(n, dtype=np.int64)
            centroids = data.mean(axis=0, keepdims=True)
            backend = "none"
            info: dict[str, Any] = {}
        else:
            result = self._fit(data, k, self.seed)
            labels, centroids, backend, info = result.labels.copy(), result.centroids, result.backend, dict(result.info)
        centroids_list = [centroids]
        total = len(centroids)
        frozen: set[int] = set()
        splits = 0
        for round_ in range(_MAX_RESPLIT_ROUNDS):
            sizes = np.bincount(labels, minlength=total)
            big = [c for c in np.flatnonzero(sizes > self.max_cluster_size) if int(c) not in frozen]
            if not big:
                break
            for c in big:
                rows = np.flatnonzero(labels == c)
                sub_k = min(len(rows), math.ceil(2 * len(rows) / self.max_cluster_size))
                sub = self._fit(data[rows], sub_k, self.seed + 7919 * (round_ + 1) + int(c))
                sub_sizes = np.bincount(sub.labels, minlength=sub_k)
                if int(np.max(sub_sizes)) >= len(rows):  # no progress (e.g. identical vectors): compare in tiles
                    frozen.add(int(c))
                    continue
                splits += 1
                if backend == "none":  # num_clusters=1 but the batch was too large: clustering did run
                    backend, info = sub.backend, {**dict(sub.info), **info}
                # sub-cluster 0 keeps id c; the others get new ids
                new_ids = np.concatenate([[c], np.arange(total, total + sub_k - 1)])
                labels[rows] = new_ids[sub.labels]
                centroids_list.append(sub.centroids[1:])
                all_c = np.concatenate(centroids_list)
                all_c[c] = sub.centroids[0]
                centroids_list = [all_c]
                total += sub_k - 1
        info["resplits"] = splits
        space = np.ascontiguousarray(np.concatenate(centroids_list), dtype=np.float32)
        norms = np.linalg.norm(space, axis=1, keepdims=True)
        centroids = np.ascontiguousarray(space / np.where(norms > 0, norms, 1), dtype=np.float32)
        return labels, centroids, space, backend, info

    def _probes(self, unit: np.ndarray, labels: np.ndarray, centroids: np.ndarray, backend: str) -> np.ndarray:
        k = len(centroids)
        m = min(self.neighbor_clusters, k - 1)
        if m <= 0:
            return labels[:, None]
        near = _backend.nearest_centroids(unit, centroids, m + 1, backend="gpu" if backend == "gpu" else "cpu")
        probes = np.empty((len(unit), m + 1), dtype=np.int64)
        probes[:, 0] = labels
        # The nearest clusters other than the row's own, nearest first; padded with the own cluster.
        other = near != labels[:, None]
        first = np.argsort(~other, axis=1, kind="stable")[:, :m]
        picked = np.take_along_axis(near, first, axis=1)
        probes[:, 1:] = np.where(np.arange(m)[None, :] < other.sum(axis=1)[:, None], picked, labels[:, None])
        return probes

    # ------------------------------------------------------------------ core

    def _keep_order(self, lengths: np.ndarray | None, n: int) -> np.ndarray:
        if self.keep == "longest":
            if lengths is None:
                msg = 'keep="longest" needs the text lengths'
                raise ValueError(msg)
            return np.lexsort((np.arange(n), -np.asarray(lengths)))
        return np.arange(n)

    def _analyse(
        self,
        lengths: np.ndarray | None,
        raw: np.ndarray,
        store_match: tuple[np.ndarray, np.ndarray, list[str | None]] | None,
    ) -> DedupReport:
        n = len(raw)
        unit = l2_normalize(raw)
        if self.normalize:
            raw = unit  # the raw copy is no longer needed: free it early on large batches
        labels, centroids, space, backend, info = self._block(unit, raw)
        probes = self._probes(unit, labels, centroids, backend)
        order = self._keep_order(lengths, n)
        ref_x = ref_labels = None
        ref_ids: Sequence[str] = []
        if isinstance(self.reference, ReferenceVectors):
            ref_raw = self.reference.matrix()
            if len(ref_raw):
                if ref_raw.shape[1] != unit.shape[1]:
                    msg = f"reference vectors have dimension {ref_raw.shape[1]} but documents have {unit.shape[1]}"
                    raise ValueError(msg)
                ref_x = l2_normalize(ref_raw)
                if self.normalize:
                    ref_labels = _backend.nearest_centroids(ref_x, centroids, 1)[:, 0]
                else:  # input rows were labelled by L2 on raw vectors: file reference rows the same way
                    ref_labels = _backend.nearest_centroids(ref_raw, space, 1, metric="l2")[:, 0]
                ref_ids = list(self.reference.ids)
        drops: list[DuplicateDrop] = []
        absorber = np.full(n, KEPT, dtype=np.int64)
        score = np.zeros(n, dtype=np.float32)
        if store_match is not None:
            matched, sims, ids = store_match
            for i in np.flatnonzero(matched):
                drops.append(DuplicateDrop(int(i), float(sims[i]), reference_id=ids[i]))
            order = order[~matched[order]]
            absorber[matched] = -2  # placeholder: handled through store_match
        sub_absorber, sub_score = leader_dedup(
            unit,
            order,
            probes,
            self.threshold,
            ref_x=ref_x,
            ref_labels=ref_labels,
            block=self.block_size,
            device="gpu" if backend == "gpu" else "cpu",
        )
        visited = np.zeros(n, dtype=bool)
        visited[order] = True
        absorber[visited] = sub_absorber[visited]
        score[visited] = sub_score[visited]
        for i in np.flatnonzero(visited & (absorber != KEPT)):
            code = int(absorber[i])
            if code >= 0:
                drops.append(DuplicateDrop(int(i), float(score[i]), kept_index=code))
            else:
                drops.append(DuplicateDrop(int(i), float(score[i]), reference_id=str(ref_ids[decode_ref(code)])))
        drops.sort(key=lambda drop: drop.index)
        dropped = {drop.index for drop in drops}
        kept = [i for i in range(n) if i not in dropped]
        info["neighbor_clusters"] = int(probes.shape[1] - 1)
        return DedupReport(kept, drops, labels.tolist(), len(centroids), backend, info)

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
    ) -> tuple[np.ndarray, np.ndarray, list[str | None]]:
        n = len(raw)
        matched = np.zeros(n, dtype=bool)
        sims = np.zeros(n, dtype=np.float32)
        ids: list[str | None] = [None] * n
        unit = l2_normalize(raw)
        for i, found in enumerate(hits):
            if not found:
                continue
            vecs = vectors_of[i]
            if vecs.shape[1] != unit.shape[1]:
                msg = f"reference store vectors have dimension {vecs.shape[1]} but documents have {unit.shape[1]}"
                raise ValueError(msg)
            s = l2_normalize(vecs) @ unit[i]
            a = int(s.argmax())
            if s[a] >= self.threshold - 1e-6:
                matched[i] = True
                sims[i] = min(1.0, float(s[a]))
                hit = found[a]
                ids[i] = (
                    hit.id
                    or (str(hit.metadata["source"]) if "source" in hit.metadata else None)
                    or "sha256:" + hashlib.sha256(hit.page_content.encode()).hexdigest()[:16]
                )
        return matched, sims, ids

    def _query_store(self, raw: np.ndarray) -> tuple[np.ndarray, np.ndarray, list[str | None]]:
        store: VectorStore = self.reference
        hits = [list(store.similarity_search_by_vector(row.tolist(), k=self.reference_k)) for row in raw]
        flat = [doc for found in hits for doc in found]
        vectors = self._store_vectors(flat) if flat else np.zeros((0, raw.shape[1]), dtype=np.float32)
        return self._match_store(raw, hits, _split(vectors, hits))

    async def _aquery_store(self, raw: np.ndarray) -> tuple[np.ndarray, np.ndarray, list[str | None]]:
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
        raw = vectors if isinstance(vectors, np.ndarray) else np.asarray(vectors, dtype=np.float32)
        if raw.ndim != 2:
            msg = f"vectors must be a 2-D matrix, got shape {raw.shape}"
            raise ValueError(msg)
        if len(raw) == 0:
            return DedupReport([], [], [], 0, "none")
        raw = np.ascontiguousarray(raw, dtype=np.float32)
        if not np.isfinite(raw).all():
            bad = np.flatnonzero(~np.isfinite(raw).all(axis=1))
            msg = f"embeddings contain NaN or infinite values at row(s) {bad[:10].tolist()}"
            raise ValueError(msg)
        return self._analyse(None if lengths is None else np.asarray(lengths), raw, None)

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
