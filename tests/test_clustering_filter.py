from __future__ import annotations

import threading

import emeans_core
import numpy as np
import pytest
from langchain_core.documents import Document
from sklearn.metrics import adjusted_rand_score

from emeans_langchain import (
    EmbeddingCache,
    EMeansClusteringFilter,
    EMeansDedupTransformer,
    EMeansDiversityCompressor,
)
from emeans_langchain.clustering_filter import select_closest
from tests.conftest import KeyedEmbeddings, blobs, make_docs

community = pytest.importorskip("langchain_community.document_transformers.embeddings_redundant_filter")
EmbeddingsClusteringFilter = community.EmbeddingsClusteringFilter


def _texts(docs):
    return [d.page_content for d in docs]


# ---------------------------------------------------------------- parity with the original


@pytest.mark.parametrize("num_closest", [1, 2])
@pytest.mark.parametrize("remove_duplicates", [False, True])
def test_parity_same_documents_on_separated_clusters(num_closest: int, remove_duplicates: bool) -> None:
    x = blobs(5, 12, dim=32, seed=3)
    docs, emb = make_docs(x)
    kwargs = {"num_clusters": 5, "num_closest": num_closest, "remove_duplicates": remove_duplicates, "sorted": True}
    ours = EMeansClusteringFilter(embeddings=emb, **kwargs).transform_documents(docs)
    theirs = EmbeddingsClusteringFilter(embeddings=emb, **kwargs).transform_documents(docs)
    # Same documents in the same (input) order: the clusters are found by both algorithms.
    assert _texts(ours) == _texts(theirs)


def test_parity_unsorted_is_same_set_grouped_by_cluster() -> None:
    x = blobs(4, 10, dim=24, seed=5)
    docs, emb = make_docs(x)
    ours = EMeansClusteringFilter(embeddings=emb, num_clusters=4, num_closest=2).transform_documents(docs)
    theirs = EmbeddingsClusteringFilter(embeddings=emb, num_clusters=4, num_closest=2).transform_documents(docs)
    # Cluster numbering differs between the two algorithms, so only the grouping order can differ.
    assert set(_texts(ours)) == set(_texts(theirs))
    clusters = [d.metadata["emeans_cluster_id"] for d in ours]
    assert clusters == sorted(clusters)


def test_partition_agreement_on_overlapping_data() -> None:
    """On harder data the algorithms legitimately differ (init, mini-batches): documented tolerance ARI >= 0.8."""
    from sklearn.cluster import KMeans

    x = blobs(8, 25, dim=16, spread=0.15, seed=11)
    sk = KMeans(n_clusters=8, random_state=42).fit(x).labels_
    ours = emeans_core.fit(x, 8, spherical=True, seed=42, device="cpu").labels
    truth = np.repeat(np.arange(8), 25)
    assert adjusted_rand_score(sk, ours) >= 0.8
    assert adjusted_rand_score(truth, ours) >= 0.8


def test_select_closest_matches_upstream_given_same_centroids(monkeypatch: pytest.MonkeyPatch) -> None:
    """The selection rules (both remove_duplicates modes) are byte-for-byte the original's."""
    import sklearn.cluster

    x = blobs(3, 6, dim=8, spread=0.6, seed=2).astype(np.float64)
    centroids = x[[0, 6, 7]] * 0.9  # overlapping on purpose: forces the duplicate rules
    captured = {}

    class FixedKMeans:
        def __init__(self, n_clusters: int, random_state: int) -> None:
            self.cluster_centers_ = centroids

        def fit(self, data):
            captured["x"] = np.asarray(data)
            return self

    monkeypatch.setattr(sklearn.cluster, "KMeans", FixedKMeans)
    for remove in (False, True):
        for closest in (1, 3, 5):
            upstream = community._filter_cluster_embeddings(x.tolist(), 3, closest, 42, remove)
            ours = [i for i, _ in select_closest(x, centroids, closest, remove)]
            assert ours == [int(i) for i in upstream]


# ---------------------------------------------------------------- edge cases


def test_fewer_documents_than_clusters_raises_like_original() -> None:
    docs, emb = make_docs(blobs(1, 3))
    with pytest.raises(ValueError, match=r"n_samples=3 should be >= n_clusters=5") as ours:
        EMeansClusteringFilter(embeddings=emb).transform_documents(docs)
    with pytest.raises(ValueError) as theirs:
        EmbeddingsClusteringFilter(embeddings=emb).transform_documents(docs)
    assert str(ours.value) in str(theirs.value)


def test_empty_input_returns_empty() -> None:
    emb = KeyedEmbeddings()
    assert EMeansClusteringFilter(embeddings=emb).transform_documents([]) == []
    assert emb.document_calls == 0


async def test_empty_input_async() -> None:
    assert await EMeansClusteringFilter(embeddings=KeyedEmbeddings()).atransform_documents([]) == []


def test_single_document() -> None:
    docs, emb = make_docs(blobs(1, 1))
    out = EMeansClusteringFilter(embeddings=emb, num_clusters=1).transform_documents(docs)
    assert _texts(out) == ["doc-0"]


def test_exact_duplicates() -> None:
    x = np.repeat(blobs(2, 1, dim=8), 4, axis=0)
    docs, emb = make_docs(x)
    out = EMeansClusteringFilter(embeddings=emb, num_clusters=2, num_closest=1, sorted=True).transform_documents(docs)
    assert len(out) == 2
    picked = {int(d.page_content.split("-")[1]) // 4 for d in out}
    assert picked == {0, 1}  # one from each group of identical vectors


def test_mixed_dimensions_error() -> None:
    emb = KeyedEmbeddings({"a": [1.0, 0.0], "b": [1.0, 0.0, 0.0]})
    docs = [Document(page_content="a"), Document(page_content="b")]
    with pytest.raises(ValueError, match="mixed embedding dimensions"):
        EMeansClusteringFilter(embeddings=emb, num_clusters=1).transform_documents(docs)


@pytest.mark.parametrize(("vector", "message"), [([0.0, 0.0], "all-zero"), ([float("nan"), 1.0], "NaN")])
def test_invalid_vectors_error(vector: list[float], message: str) -> None:
    emb = KeyedEmbeddings({"a": [1.0, 0.0], "b": vector})
    docs = [Document(page_content="a"), Document(page_content="b")]
    with pytest.raises(ValueError, match=message):
        EMeansClusteringFilter(embeddings=emb, num_clusters=1).transform_documents(docs)


def test_zero_vector_allowed_without_normalize() -> None:
    emb = KeyedEmbeddings({"a": [1.0, 0.0], "b": [0.0, 0.0], "c": [0.9, 0.1]})
    docs = [Document(page_content=t) for t in "abc"]
    out = EMeansClusteringFilter(embeddings=emb, num_clusters=2, normalize=False).transform_documents(docs)
    assert len(out) == 2


def test_invalid_parameters() -> None:
    with pytest.raises(ValueError):
        EMeansClusteringFilter(embeddings=KeyedEmbeddings(), num_clusters=0)
    with pytest.raises(ValueError):
        EMeansClusteringFilter(embeddings=KeyedEmbeddings(), device="tpu")  # type: ignore[arg-type]


@pytest.mark.parametrize("device", ["auto", "cpu", "gpu", "rocm", "cuda"], ids="device={}".format)
def test_device_names_accepted(device: str) -> None:
    assert EMeansClusteringFilter(embeddings=KeyedEmbeddings(), device=device).device == device
    assert EMeansDedupTransformer(device=device).device == device
    assert EMeansDiversityCompressor(device=device).device == device


@pytest.mark.gpu
@pytest.mark.filterwarnings("error::FutureWarning")
def test_gpu_device_runs_without_deprecation_warning() -> None:
    x = blobs(5, 12, dim=32, seed=3)
    docs, emb = make_docs(x)
    on_cpu, on_gpu = (
        EMeansClusteringFilter(embeddings=emb, num_clusters=5, num_closest=1, device=device).transform_documents(docs)
        for device in ("cpu", "gpu")
    )
    assert sorted(_texts(on_gpu)) == sorted(_texts(on_cpu))
    report = EMeansDedupTransformer(num_clusters=5, max_cluster_size=20, device="gpu").find_duplicates_vectors(x)
    assert report.kept


# ---------------------------------------------------------------- metadata, reuse, determinism


def test_metadata_written_and_inputs_untouched() -> None:
    docs, emb = make_docs(blobs(3, 4))
    docs[0].metadata["emeans_cluster_id"] = "user value"
    before = [dict(d.metadata) for d in docs]
    out = EMeansClusteringFilter(embeddings=emb, num_clusters=3, num_closest=4).transform_documents(docs)
    assert [d.metadata for d in docs] == before
    by_text = {d.page_content: d for d in out}
    assert by_text["doc-0"].metadata["emeans_cluster_id"] == "user value"  # never overwritten
    assert all(isinstance(d.metadata["emeans_cluster_id"], int) for d in out if d.page_content != "doc-0")
    assert all(d.id is not None for d in out)


def test_metadata_opt_out_returns_original_objects() -> None:
    docs, emb = make_docs(blobs(3, 4))
    out = EMeansClusteringFilter(embeddings=emb, num_clusters=3, add_metadata=False).transform_documents(docs)
    assert all(any(o is d for d in docs) for o in out)


def test_reuses_metadata_embeddings_and_stateful_documents() -> None:
    x = blobs(3, 4)
    docs = [Document(page_content=f"t{i}", metadata={"embedding": v.tolist()}) for i, v in enumerate(x)]
    emb = KeyedEmbeddings()
    EMeansClusteringFilter(embeddings=emb, num_clusters=3).transform_documents(docs)
    assert emb.document_calls == 0

    stateful = community.get_stateful_documents([Document(page_content=f"t{i}") for i in range(len(x))])
    for doc, v in zip(stateful, x):
        doc.state["embedded_doc"] = v.tolist()
    out = EMeansClusteringFilter(embeddings=emb, num_clusters=3).transform_documents(stateful)
    assert emb.document_calls == 0
    assert all("embedded_doc" in d.state for d in out)  # state survives, as in the original


def test_embedding_cache() -> None:
    docs, emb = make_docs(blobs(3, 4))
    cache = EmbeddingCache()
    f = EMeansClusteringFilter(embeddings=emb, num_clusters=3, embedding_cache=cache)
    f.transform_documents(docs)
    f.transform_documents(docs)
    assert emb.document_calls == 1
    assert cache.hits == len(docs)


def test_deterministic_with_fixed_seed() -> None:
    x = blobs(6, 10, spread=0.4, seed=9)
    docs, emb = make_docs(x)
    f = EMeansClusteringFilter(embeddings=emb, num_clusters=6, num_closest=2, device="cpu")
    first = f.transform_documents(docs)
    second = f.transform_documents(docs)
    assert [(d.page_content, d.metadata) for d in first] == [(d.page_content, d.metadata) for d in second]


def test_random_state_none() -> None:
    docs, emb = make_docs(blobs(3, 5))
    assert len(EMeansClusteringFilter(embeddings=emb, num_clusters=3, random_state=None).transform_documents(docs)) == 3


async def test_async_runs_clustering_off_the_event_loop(monkeypatch: pytest.MonkeyPatch) -> None:
    docs, emb = make_docs(blobs(3, 5))
    f = EMeansClusteringFilter(embeddings=emb, num_clusters=3)
    loop_thread = threading.get_ident()
    seen: list[int] = []
    original = EMeansClusteringFilter._select

    def spy(self, *args, **kwargs):
        seen.append(threading.get_ident())
        return original(self, *args, **kwargs)

    monkeypatch.setattr(EMeansClusteringFilter, "_select", spy)
    out = await f.atransform_documents(docs)
    assert len(out) == 3
    assert seen and seen[0] != loop_thread
    assert emb.async_calls == 1 and emb.document_calls == 0
    assert _texts(out) == _texts(f.transform_documents(docs))
