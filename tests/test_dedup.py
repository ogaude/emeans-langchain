from __future__ import annotations

import threading

import emeans_core
import numpy as np
import pytest
from langchain_core.documents import Document
from langchain_core.vectorstores import InMemoryVectorStore

from emeans_langchain import EMeansDedupTransformer, ReferenceVectors
from tests.conftest import KeyedEmbeddings, blobs, make_docs


def near_duplicates(n_unique: int, dup_rate: float, dim: int, noise: float, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Unit vectors with injected near-duplicates; returns (x, source) where source[i] = original row or -1."""
    rng = np.random.default_rng(seed)
    base = rng.standard_normal((n_unique, dim)).astype(np.float32)
    base /= np.linalg.norm(base, axis=1, keepdims=True)
    n_dup = int(n_unique * dup_rate)
    src = rng.integers(0, n_unique, n_dup)
    dups = base[src] + noise * rng.standard_normal((n_dup, dim)).astype(np.float32) / np.sqrt(dim)
    dups /= np.linalg.norm(dups, axis=1, keepdims=True)
    x = np.vstack([base, dups])
    source = np.concatenate([np.full(n_unique, -1), src])
    perm = rng.permutation(len(x))
    inverse = np.argsort(perm)
    source = np.where(source[perm] >= 0, inverse[np.maximum(source[perm], 0)], -1)
    return x[perm].astype(np.float32), source


def _texts(docs):
    return [d.page_content for d in docs]


# ---------------------------------------------------------------- behaviour


def test_exact_duplicates_keep_first_with_provenance() -> None:
    x = blobs(3, 1, dim=8)
    x = np.vstack([x, x[0], x[2], x[0]])  # rows 3, 5 duplicate row 0; row 4 duplicates row 2
    docs, emb = make_docs(x)
    out = EMeansDedupTransformer(embeddings=emb).transform_documents(docs)
    assert _texts(out) == ["doc-0", "doc-1", "doc-2"]
    absorbed = out[0].metadata["emeans_duplicates"]
    assert [a["index"] for a in absorbed] == [3, 5]
    assert absorbed[0]["id"] == "id-3" and absorbed[0]["source"] == "s3"
    assert absorbed[0]["score"] == pytest.approx(1.0)
    assert "emeans_duplicates" not in out[1].metadata


def test_keep_longest() -> None:
    v = blobs(1, 1, dim=8)[0].tolist()
    emb = KeyedEmbeddings({"short": v, "a much longer text": v, "mid text": v})
    docs = [Document(page_content=t) for t in ("short", "a much longer text", "mid text")]
    out = EMeansDedupTransformer(embeddings=emb, keep="longest").transform_documents(docs)
    assert _texts(out) == ["a much longer text"]
    assert sorted(a["index"] for a in out[0].metadata["emeans_duplicates"]) == [0, 2]


def test_threshold_boundary() -> None:
    a = np.array([1.0, 0.0], dtype=np.float32)
    b = np.array([0.92, np.sqrt(1 - 0.92**2)], dtype=np.float32)  # cosine 0.92 exactly
    c = np.array([0.0, 1.0], dtype=np.float32)
    emb = KeyedEmbeddings({"a": a.tolist(), "b": b.tolist(), "c": c.tolist()})
    docs = [Document(page_content=t) for t in "abc"]
    assert _texts(EMeansDedupTransformer(embeddings=emb, threshold=0.92).transform_documents(docs)) == ["a", "c"]
    assert _texts(EMeansDedupTransformer(embeddings=emb, threshold=0.93).transform_documents(docs)) == ["a", "b", "c"]


def test_report_mode_and_find_duplicates() -> None:
    x = blobs(2, 1, dim=8)
    x = np.vstack([x, x[1]])
    docs, emb = make_docs(x)
    t = EMeansDedupTransformer(embeddings=emb, mode="report")
    out = t.transform_documents(docs)
    assert _texts(out) == _texts(docs)
    assert out[2].metadata["emeans_duplicate_of"]["index"] == 1
    assert out[2].metadata["emeans_duplicate_of"]["score"] == pytest.approx(1.0)
    report = t.find_duplicates(docs)
    assert report.kept == [0, 1]
    assert [(d.index, d.kept_index) for d in report.drops] == [(2, 1)]


def test_edge_cases() -> None:
    emb = KeyedEmbeddings()
    t = EMeansDedupTransformer(embeddings=emb)
    assert t.transform_documents([]) == []
    docs, emb = make_docs(blobs(1, 1))
    assert _texts(EMeansDedupTransformer(embeddings=emb).transform_documents(docs)) == ["doc-0"]
    mixed = KeyedEmbeddings({"a": [1.0, 0.0], "b": [1.0, 0.0, 0.0]})
    with pytest.raises(ValueError, match="mixed embedding dimensions"):
        EMeansDedupTransformer(embeddings=mixed).transform_documents([Document(page_content=t) for t in "ab"])
    zero = KeyedEmbeddings({"a": [1.0, 0.0], "b": [0.0, 0.0]})
    with pytest.raises(ValueError, match="all-zero"):
        EMeansDedupTransformer(embeddings=zero).transform_documents([Document(page_content=t) for t in "ab"])
    nan = KeyedEmbeddings({"a": [1.0, 0.0], "b": [float("nan"), 0.0]})
    with pytest.raises(ValueError, match="NaN"):
        EMeansDedupTransformer(embeddings=nan).transform_documents([Document(page_content=t) for t in "ab"])
    with pytest.raises(ValueError):
        EMeansDedupTransformer(threshold=1.5)
    with pytest.raises(ValueError):
        EMeansDedupTransformer(reference=[1, 2, 3])


def test_num_clusters_larger_than_input_is_clamped(caplog: pytest.LogCaptureFixture) -> None:
    x = blobs(6, 1, dim=8)  # six distinct directions
    docs, emb = make_docs(np.vstack([x, x[0]]))
    with caplog.at_level("WARNING", logger="emeans_core"):
        out = EMeansDedupTransformer(embeddings=emb, num_clusters=50).transform_documents(docs)
    assert len(out) == 6
    assert "larger than the 7 documents" in caplog.text


# ---------------------------------------------------------------- blocking correctness


@pytest.mark.parametrize("neighbors", [0, 1, 2])
def test_blocking_drops_are_verified_and_recall_is_high(neighbors: int) -> None:
    x, source = near_duplicates(3000, 0.2, dim=32, noise=0.15, seed=4)
    docs = [Document(page_content=f"d{i}", metadata={"embedding": v.tolist()}) for i, v in enumerate(x)]
    t = EMeansDedupTransformer(num_clusters=40, neighbor_clusters=neighbors, device="cpu")
    report = t.find_duplicates(docs)
    # the exact leader rule: no blocking when the whole batch fits one cluster
    exact_drops = {d.index for d in emeans_core.dedup(x, max_cluster_size=len(x), device="cpu").drops}
    ours = {d.index for d in report.drops}
    for drop in report.drops:  # every drop is a verified pair above the threshold
        assert float(x[drop.index] @ x[drop.kept_index]) >= 0.92 - 1e-5
        assert drop.kept_index in report.kept or drop.kept_index < drop.index
    recall = len(ours & exact_drops) / len(exact_drops)
    assert recall >= {0: 0.85, 1: 0.95, 2: 0.97}[neighbors]
    assert report.num_clusters == 40


def test_oversized_clusters_are_resplit() -> None:
    x, _ = near_duplicates(4000, 0.1, dim=16, noise=0.1, seed=2)
    docs = [Document(page_content=f"d{i}", metadata={"embedding": v.tolist()}) for i, v in enumerate(x)]
    report = EMeansDedupTransformer(num_clusters=2, max_cluster_size=500, device="cpu").find_duplicates(docs)
    assert report.info["resplits"] > 0
    assert report.num_clusters > 2
    assert np.bincount(report.cluster_ids).max() <= 500 * 2


def test_identical_vectors_cannot_be_split_but_dedup_still_works() -> None:
    v = blobs(1, 1, dim=8)
    x = np.vstack([np.repeat(v, 3000, axis=0), blobs(5, 1, dim=8, seed=9)])
    docs = [Document(page_content=f"d{i}", metadata={"embedding": r.tolist()}) for i, r in enumerate(x)]
    out = EMeansDedupTransformer(num_clusters=2, max_cluster_size=256, device="cpu").transform_documents(docs)
    assert len(out) == 6
    assert len(out[0].metadata["emeans_duplicates"]) == 2999


# ---------------------------------------------------------------- incremental ingestion


def test_reference_vectors() -> None:
    x = blobs(4, 1, dim=8)
    docs, emb = make_docs(x)
    ref = ReferenceVectors(vectors=x[[1, 3]] * 2.0, ids=["old-1", "old-3"])
    out = EMeansDedupTransformer(embeddings=emb, reference=ref).transform_documents(docs)
    assert _texts(out) == ["doc-0", "doc-2"]
    report = EMeansDedupTransformer(embeddings=emb, reference=ref).find_duplicates(docs)
    assert {(d.index, d.reference_id) for d in report.drops} == {(1, "old-1"), (3, "old-3")}
    marked = EMeansDedupTransformer(embeddings=emb, reference=ref, mode="report").transform_documents(docs)
    assert marked[1].metadata["emeans_duplicate_of"] == {"reference_id": "old-1", "score": pytest.approx(1.0)}


def test_reference_vectors_dimension_mismatch() -> None:
    docs, emb = make_docs(blobs(2, 1, dim=8))
    with pytest.raises(ValueError, match="dimension"):
        EMeansDedupTransformer(embeddings=emb, reference=ReferenceVectors([[1.0, 0.0]], ["r"])).transform_documents(
            docs
        )


def test_reference_vectors_with_blocking() -> None:
    x, _ = near_duplicates(2000, 0.0, dim=16, noise=0.0, seed=3)
    ref_rows = np.arange(0, 2000, 10)
    docs = [Document(page_content=f"d{i}", metadata={"embedding": v.tolist()}) for i, v in enumerate(x)]
    ref = ReferenceVectors(x[ref_rows], [f"r{i}" for i in ref_rows])
    report = EMeansDedupTransformer(reference=ref, num_clusters=30, device="cpu").find_duplicates(docs)
    assert {d.index for d in report.drops} == set(ref_rows.tolist())


def test_vector_store_reference() -> None:
    x = blobs(4, 1, dim=8)
    texts = [f"doc-{i}" for i in range(4)]
    emb = KeyedEmbeddings({t: v.tolist() for t, v in zip(texts, x)})
    emb.table["indexed"] = x[2].tolist()
    emb.table["other"] = blobs(1, 1, dim=8, seed=77)[0].tolist()
    store = InMemoryVectorStore(embedding=emb)
    store.add_documents([Document(page_content="indexed", id="kept-2"), Document(page_content="other", id="o")])
    docs = [Document(page_content=t) for t in texts]
    t = EMeansDedupTransformer(embeddings=emb, reference=store, reference_k=2)
    assert _texts(t.transform_documents(docs)) == ["doc-0", "doc-1", "doc-3"]
    assert [(d.index, d.reference_id) for d in t.find_duplicates(docs).drops] == [(2, "kept-2")]


async def test_vector_store_reference_async() -> None:
    x = blobs(3, 1, dim=8)
    texts = [f"doc-{i}" for i in range(3)]
    emb = KeyedEmbeddings({t: v.tolist() for t, v in zip(texts, x)})
    emb.table["indexed"] = x[0].tolist()
    store = InMemoryVectorStore(embedding=emb)
    await store.aadd_documents([Document(page_content="indexed", id="r0")])
    t = EMeansDedupTransformer(embeddings=emb, reference=store)
    out = await t.atransform_documents([Document(page_content=s) for s in texts])
    assert _texts(out) == ["doc-1", "doc-2"]


def test_exact_copies_of_dominant_values_at_threshold_one() -> None:
    """Normalising a vector with one dominant value can leave its squared norm below 1 - 1e-6."""
    rows = np.repeat(np.linspace(2e-4, 3e-4, 400, dtype=np.float32)[::5, None], 127, axis=1)
    rows[:, 0] = 1
    for row in rows:
        copies = np.stack([row, row])
        assert EMeansDedupTransformer(threshold=1.0).find_duplicates_vectors(copies).kept == [0]
        reference = ReferenceVectors(row[None], ["r"])
        assert EMeansDedupTransformer(threshold=1.0, reference=reference).find_duplicates_vectors(row[None]).kept == []
        emb = KeyedEmbeddings({"a": row.tolist()})
        store = InMemoryVectorStore(embedding=emb)
        store.add_documents([Document(page_content="a", id="r")])
        from_store = EMeansDedupTransformer(embeddings=emb, threshold=1.0, reference=store)
        assert from_store.find_duplicates([Document(page_content="a")]).kept == []


# ---------------------------------------------------------------- async, determinism


async def test_async_matches_sync_off_loop(monkeypatch: pytest.MonkeyPatch) -> None:
    x, _ = near_duplicates(300, 0.3, dim=16, noise=0.1, seed=6)
    docs, emb = make_docs(x)
    t = EMeansDedupTransformer(embeddings=emb, num_clusters=5, device="cpu")
    threads: list[int] = []
    original = EMeansDedupTransformer._analyse

    def spy(self, *args, **kwargs):
        threads.append(threading.get_ident())
        return original(self, *args, **kwargs)

    monkeypatch.setattr(EMeansDedupTransformer, "_analyse", spy)
    out = await t.atransform_documents(docs)
    assert threads[0] != threading.get_ident()
    assert emb.async_calls == 1
    assert _texts(out) == _texts(t.transform_documents(docs))


def test_deterministic() -> None:
    x, _ = near_duplicates(5000, 0.2, dim=16, noise=0.3, seed=5)
    docs = [Document(page_content=f"d{i}", metadata={"embedding": v.tolist()}) for i, v in enumerate(x)]
    t = EMeansDedupTransformer(device="cpu", threshold=0.9)
    a, b = t.find_duplicates(docs), t.find_duplicates(docs)
    assert a.kept == b.kept and a.drops == b.drops and a.cluster_ids == b.cluster_ids
    assert a.num_clusters == round(np.sqrt(len(x)))


def test_find_duplicates_vectors_matches_documents_path() -> None:
    x, _ = near_duplicates(1500, 0.2, dim=16, noise=0.2, seed=8)
    docs = [Document(page_content="x" * (i % 7 + 1), metadata={"embedding": v.tolist()}) for i, v in enumerate(x)]
    for keep in ("first", "longest"):
        t = EMeansDedupTransformer(num_clusters=10, keep=keep, device="cpu")
        a = t.find_duplicates(docs)
        b = t.find_duplicates_vectors(x, lengths=[len(d.page_content) for d in docs])
        assert a.kept == b.kept
        assert a.drops == b.drops
    with pytest.raises(ValueError, match="needs the text lengths"):
        EMeansDedupTransformer(keep="longest").find_duplicates_vectors(x)
    assert EMeansDedupTransformer().find_duplicates_vectors(np.zeros((0, 4))).kept == []
    # As in 0.1.1: lengths are ignored with keep="first", whatever their count.
    assert EMeansDedupTransformer(device="cpu").find_duplicates_vectors(x, lengths=[1, 2]).kept == (
        EMeansDedupTransformer(device="cpu").find_duplicates_vectors(x).kept
    )


def test_num_clusters_one_on_large_batch_reports_clustering() -> None:
    x, _ = near_duplicates(3000, 0.1, dim=16, noise=0.1, seed=12)
    report = EMeansDedupTransformer(num_clusters=1, max_cluster_size=1000, device="cpu").find_duplicates_vectors(x)
    assert report.info["resplits"] > 0
    assert report.backend == "cpu"
    assert "train_ns" in report.info


def test_reference_labels_follow_raw_geometry_without_normalize() -> None:
    rng = np.random.default_rng(0)
    # Two clusters that differ by length, not direction: cosine filing would mix them up.
    base = rng.standard_normal((1, 8)).astype(np.float32)
    small = base + 0.01 * rng.standard_normal((400, 8)).astype(np.float32)
    large = 10 * base + 0.1 * rng.standard_normal((400, 8)).astype(np.float32)
    other = rng.standard_normal((400, 8)).astype(np.float32) * 3
    x = np.vstack([small, large, other]).astype(np.float32)
    ref = ReferenceVectors(vectors=x[[5, 405, 805]], ids=["a", "b", "c"])
    t = EMeansDedupTransformer(normalize=False, num_clusters=3, neighbor_clusters=0, threshold=0.9999, reference=ref)
    report = t.find_duplicates_vectors(x)
    by_ref = {d.index: d.reference_id for d in report.drops if d.reference_id is not None}
    assert by_ref.get(805) == "c"


def test_reference_vectors_count_must_match_ids() -> None:
    docs, emb = make_docs(blobs(2, 1, dim=8))
    with pytest.raises(ValueError, match="vectors but 0 ids"):
        EMeansDedupTransformer(embeddings=emb, reference=ReferenceVectors([[1.0] * 8], [])).transform_documents(docs)
    assert (
        len(EMeansDedupTransformer(embeddings=emb, reference=ReferenceVectors([], [])).transform_documents(docs)) == 2
    )


def test_vector_store_hit_without_id_gets_content_hash() -> None:
    x = blobs(2, 1, dim=8)
    emb = KeyedEmbeddings({"doc-0": x[0].tolist(), "doc-1": x[1].tolist(), "indexed": x[0].tolist()})

    class NoIdStore(InMemoryVectorStore):
        def similarity_search_by_vector(self, embedding, k=4, **kwargs):
            return [Document(page_content=d.page_content) for d in super().similarity_search_by_vector(embedding, k)]

    store = NoIdStore(embedding=emb)
    store.add_documents([Document(page_content="indexed")])
    report = EMeansDedupTransformer(embeddings=emb, reference=store).find_duplicates(
        [Document(page_content="doc-0"), Document(page_content="doc-1")]
    )
    assert len(report.drops) == 1
    assert report.drops[0].reference_id.startswith("sha256:")
