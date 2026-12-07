# The selection logic in `select_closest` is adapted from `_filter_cluster_embeddings` in
# langchain-community (langchain_community/document_transformers/embeddings_redundant_filter.py),
# Copyright (c) 2024 LangChain, released under the MIT License. See THIRD_PARTY_NOTICES.md.
"""Drop-in replacement for langchain-community's ``EmbeddingsClusteringFilter``."""

from __future__ import annotations

import asyncio
import os
from collections.abc import Sequence
from typing import Any, Literal

import numpy as np
from emeans_core import DEFAULT_GPU_THRESHOLD, EmbeddingCache, fit, prepare
from langchain_core.documents import BaseDocumentTransformer, Document
from langchain_core.embeddings import Embeddings
from pydantic import BaseModel, ConfigDict, field_validator

from emeans_langchain._vectors import aget_vectors, get_vectors, with_metadata

CLUSTER_KEY = "emeans_cluster_id"


def select_closest(
    x: np.ndarray,
    centroids: np.ndarray,
    num_closest: int,
    remove_duplicates: bool,
) -> list[tuple[int, int]]:
    """Pick the ``num_closest`` rows nearest each centroid, cluster by cluster (same rules as upstream).

    With ``remove_duplicates=False`` a row already picked for an earlier cluster is skipped and the
    next closest one is taken; with ``True`` it is dropped without replacement.

    Returns ``(row, cluster)`` pairs in selection order.
    """
    closest: list[tuple[int, int]] = []
    chosen: set[int] = set()
    for cluster, center in enumerate(centroids):
        order = np.argsort(np.linalg.norm(x - center, axis=1), kind="stable")
        if remove_duplicates:
            picked = [int(i) for i in order[:num_closest] if int(i) not in chosen]
        else:
            picked = [int(i) for i in order if int(i) not in chosen][:num_closest]
        closest.extend((i, cluster) for i in picked)
        chosen.update(picked)
    return closest


class EMeansClusteringFilter(BaseDocumentTransformer, BaseModel):
    """Cluster document embeddings with e-means and keep the documents closest to each centre.

    A drop-in replacement for ``langchain_community``'s ``EmbeddingsClusteringFilter``: the same
    parameters, defaults and output rules, with e-means instead of scikit-learn's ``KMeans``.

    Differences from the original, all documented in the README:

    * an empty input returns ``[]`` (the original raises inside scikit-learn);
    * embeddings are L2-normalised before clustering by default (``normalize=True``); set
      ``normalize=False`` for the original's Euclidean clustering of raw vectors;
    * each returned document gets ``metadata["emeans_cluster_id"]`` unless ``add_metadata=False``;
    * the original returns stateful documents carrying their embedding; this one returns plain
      ``Document`` copies (stateful inputs stay stateful);
    * returned documents are copies only when metadata is added; input metadata is never mutated
      (stateful inputs get their computed embedding in ``state``).

    Example:
        .. code-block:: python

            from emeans_langchain import EMeansClusteringFilter

            filter = EMeansClusteringFilter(embeddings=embeddings, num_clusters=5, num_closest=1)
            docs = filter.transform_documents(docs)
    """

    embeddings: Embeddings | None = None
    """Embeddings model, used for documents whose vector is not already known."""
    num_clusters: int = 5
    """Number of clusters. Groups of documents with similar meaning."""
    num_closest: int = 1
    """The number of closest vectors to return for each cluster center."""
    random_state: int | None = 42
    """Seed for e-means. ``None`` draws a fresh seed for every call (results then vary)."""
    sorted: bool = False
    """By default results are grouped by cluster; ``True`` restores the input order."""
    remove_duplicates: bool = False
    """``False``: a document already picked for an earlier cluster is replaced by the next closest.
    ``True``: it is dropped without replacement (fewer results when clusters overlap)."""

    normalize: bool = True
    """L2-normalise embeddings before clustering, so Euclidean k-means ranks like cosine similarity."""
    add_metadata: bool = True
    """Write ``metadata["emeans_cluster_id"]`` on returned documents (existing keys are never overwritten)."""
    metadata_embedding_key: str | None = "embedding"
    """Metadata key holding a precomputed vector to reuse instead of re-embedding; ``None`` disables."""
    embedding_cache: EmbeddingCache | None = None
    """Optional cache of embeddings keyed by text."""
    device: Literal["auto", "cpu", "gpu", "rocm", "cuda"] = "auto"
    """``"auto"`` (GPU only above ``gpu_threshold``), ``"cpu"``, ``"gpu"`` (any GPU torch sees), ``"rocm"``
    (AMD only) or ``"cuda"`` (any GPU for now; deprecated on AMD GPUs, use ``"gpu"``)."""
    precision: Literal["fp32", "bf16", "fp16"] = "fp32"
    """Training precision on the GPU. The CPU backend always runs FP32."""
    nepochs: float | None = None
    """e-means passes over the data; ``None``: 20 when ``n * k <= 1e7``, else 5."""
    init: Literal["auto", "k-means++", "sample"] = "auto"
    """Seeding: k-means++ (better partitions on small inputs), e-means' sampled rows, or ``"auto"``
    (k-means++ when ``n * k <= 1e7``)."""
    deterministic: bool = False
    """On a GPU, request PyTorch deterministic algorithms while training. No effect on CPU."""
    gpu_threshold: float = DEFAULT_GPU_THRESHOLD
    """With ``device="auto"``, use a GPU only when ``n * num_clusters`` reaches this value."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    @field_validator("num_clusters", "num_closest")
    @classmethod
    def _positive(cls, value: int) -> int:
        if value < 1:
            msg = f"must be >= 1, got {value}"
            raise ValueError(msg)
        return value

    def _seed(self) -> int:
        if self.random_state is None:
            return int.from_bytes(os.urandom(4), "little") & 0x7FFFFFFF
        return int(self.random_state)

    def _select(self, documents: Sequence[Document], x: np.ndarray) -> list[Document]:
        n = len(documents)
        if n < self.num_clusters:
            # Same condition and wording as scikit-learn's KMeans, which the original filter raises.
            msg = f"n_samples={n} should be >= n_clusters={self.num_clusters}."
            raise ValueError(msg)
        x = prepare(x, self.normalize)
        result = fit(
            x,
            self.num_clusters,
            spherical=self.normalize,
            seed=self._seed(),
            device=self.device,
            precision=self.precision,
            nepochs=self.nepochs,
            deterministic=self.deterministic,
            gpu_threshold=self.gpu_threshold,
            init=self.init,
        )
        picked = select_closest(x, result.centroids, self.num_closest, self.remove_duplicates)
        if self.sorted:
            picked = sorted(picked)
        if not self.add_metadata:
            return [documents[i] for i, _ in picked]
        return [
            with_metadata(documents[i], {CLUSTER_KEY: cluster}, owner="EMeansClusteringFilter") for i, cluster in picked
        ]

    def transform_documents(self, documents: Sequence[Document], **kwargs: Any) -> Sequence[Document]:
        """Keep the documents closest to each cluster centre."""
        if not documents:
            return []
        x = get_vectors(
            documents, self.embeddings, metadata_key=self.metadata_embedding_key, cache=self.embedding_cache
        )
        return self._select(documents, x)

    async def atransform_documents(self, documents: Sequence[Document], **kwargs: Any) -> Sequence[Document]:
        """Async version: embeds with ``aembed_documents`` and clusters in a worker thread."""
        if not documents:
            return []
        x = await aget_vectors(
            documents, self.embeddings, metadata_key=self.metadata_embedding_key, cache=self.embedding_cache
        )
        return await asyncio.to_thread(self._select, documents, x)
