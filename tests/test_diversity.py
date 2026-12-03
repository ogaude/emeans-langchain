from __future__ import annotations

import logging
import threading

import numpy as np
import pytest
from langchain_core.documents import Document

from emeans_langchain import EmbeddingCache, EMeansDiversityCompressor
from tests.conftest import KeyedEmbeddings, blobs, make_docs


def _query_near(x: np.ndarray, row: int, emb: KeyedEmbeddings, text: str = "q") -> str:
    emb.table[text] = (x[row] + 0.01).tolist()
    return text


def _cluster_of(doc: Document) -> int:
    return int(doc.page_content.split("-")[1]) // 5


def test_one_document_per_cluster_ordered_by_relevance() -> None:
    x = blobs(3, 5, dim=16, seed=1)
    docs, emb = make_docs(x)
    q = _query_near(x, 7, emb)  # cluster 1
    out = EMeansDiversityCompressor(embeddings=emb, top_n=3).compress_documents(docs, q)
    assert len(out) == 3
    assert {_cluster_of(d) for d in out} == {0, 1, 2}
    assert out[0].page_content == "doc-7"
    sims = [d.metadata["emeans_query_similarity"] for d in out]
    assert sims == sorted(sims, reverse=True)


def test_plain_top_n_would_not_be_diverse() -> None:
    """Sanity check of the fixture: by relevance alone the top 3 all come from one cluster."""
    x = blobs(3, 5, dim=16, seed=1)
    docs, emb = make_docs(x)
    q = np.asarray(_query_near(x, 7, emb) and emb.table["q"])
    top = np.argsort(-(x @ (q / np.linalg.norm(q))))[:3]
    assert len({int(i) // 5 for i in top}) == 1


def test_docs_per_cluster() -> None:
    x = blobs(3, 5, dim=16, seed=1)
    docs, emb = make_docs(x)
    q = _query_near(x, 0, emb)
    out = EMeansDiversityCompressor(embeddings=emb, top_n=6, num_clusters=3, docs_per_cluster=2).compress_documents(
        docs, q
    )
    clusters = [_cluster_of(d) for d in out]
    assert len(out) == 6
    assert all(clusters.count(c) == 2 for c in range(3))


def test_top_n_larger_than_input() -> None:
    docs, emb = make_docs(blobs(2, 2))
    out = EMeansDiversityCompressor(embeddings=emb, top_n=10).compress_documents(docs, "q")
    assert len(out) == 4


def test_num_clusters_clamped_with_warning(caplog: pytest.LogCaptureFixture) -> None:
    docs, emb = make_docs(blobs(1, 3))
    with caplog.at_level(logging.WARNING, logger="emeans_langchain"):
        out = EMeansDiversityCompressor(embeddings=emb, top_n=2, num_clusters=10).compress_documents(docs, "q")
    assert len(out) == 2
    assert "larger than the 3 documents" in caplog.text


def test_empty_and_single() -> None:
    emb = KeyedEmbeddings()
    c = EMeansDiversityCompressor(embeddings=emb)
    assert c.compress_documents([], "q") == []
    assert emb.query_calls == 0
    docs, emb = make_docs(blobs(1, 1))
    assert len(EMeansDiversityCompressor(embeddings=emb).compress_documents(docs, "q")) == 1


def test_exact_duplicates_collapse_to_one() -> None:
    x = np.repeat(blobs(1, 1, dim=8), 4, axis=0)
    x = np.vstack([x, blobs(1, 1, dim=8, seed=5)])
    docs, emb = make_docs(x)
    out = EMeansDiversityCompressor(embeddings=emb, top_n=2).compress_documents(docs, "q")
    assert sorted(d.page_content for d in out)[-1] == "doc-4"


def test_reuses_vector_store_embeddings_and_cache() -> None:
    x = blobs(3, 4)
    docs = [Document(page_content=f"t{i}", metadata={"embedding": v.tolist()}) for i, v in enumerate(x)]
    emb = KeyedEmbeddings({"q": x[0].tolist()})
    cache = EmbeddingCache()
    c = EMeansDiversityCompressor(embeddings=emb, top_n=3, embedding_cache=cache)
    c.compress_documents(docs, "q")
    c.compress_documents(docs, "q")
    assert emb.document_calls == 0
    assert emb.query_calls == 1  # the query vector comes from the cache the second time

    plain, emb2 = make_docs(x)
    c2 = EMeansDiversityCompressor(embeddings=emb2, top_n=3, embedding_cache=EmbeddingCache())
    c2.compress_documents(plain, "q")
    c2.compress_documents(plain, "q")
    assert emb2.document_calls == 1


def test_errors() -> None:
    docs, emb = make_docs(blobs(2, 2, dim=8))
    emb.table["q"] = [1.0, 0.0]
    with pytest.raises(ValueError, match="query embedding has dimension 2"):
        EMeansDiversityCompressor(embeddings=emb).compress_documents(docs, "q")
    with pytest.raises(ValueError, match="needs `embeddings`"):
        EMeansDiversityCompressor(embeddings=None).compress_documents(
            [Document(page_content="a", metadata={"embedding": [1.0, 0.0]})], "q"
        )
    with pytest.raises(ValueError):
        EMeansDiversityCompressor(embeddings=emb, top_n=0)


def test_metadata_opt_out_and_no_overwrite() -> None:
    docs, emb = make_docs(blobs(3, 2))
    docs[0].metadata["emeans_query_similarity"] = "mine"
    out = EMeansDiversityCompressor(embeddings=emb, top_n=6).compress_documents(docs, "q")
    first = next(d for d in out if d.page_content == "doc-0")
    assert first.metadata["emeans_query_similarity"] == "mine"
    out = EMeansDiversityCompressor(embeddings=emb, top_n=6, add_metadata=False).compress_documents(docs, "q")
    assert all("emeans_cluster_id" not in d.metadata for d in out)


async def test_async_matches_sync_and_runs_in_thread(monkeypatch: pytest.MonkeyPatch) -> None:
    x = blobs(4, 5, seed=3)
    docs, emb = make_docs(x)
    q = _query_near(x, 2, emb)
    c = EMeansDiversityCompressor(embeddings=emb, top_n=4)
    threads: list[int] = []
    original = EMeansDiversityCompressor._select

    def spy(self, *args, **kwargs):
        threads.append(threading.get_ident())
        return original(self, *args, **kwargs)

    monkeypatch.setattr(EMeansDiversityCompressor, "_select", spy)
    out = await c.acompress_documents(docs, q)
    assert threads[0] != threading.get_ident()
    assert emb.async_calls == 2 and emb.document_calls == 0 and emb.query_calls == 0
    assert [d.page_content for d in out] == [d.page_content for d in c.compress_documents(docs, q)]


def test_contextual_compression_retriever_pipeline() -> None:
    classic = pytest.importorskip("langchain_classic.retrievers")
    from langchain_core.vectorstores import InMemoryVectorStore

    x = blobs(4, 5, dim=16, seed=8)
    docs, emb = make_docs(x)
    store = InMemoryVectorStore(embedding=emb)
    store.add_documents(docs)
    q = _query_near(x, 11, emb)
    retriever = classic.ContextualCompressionRetriever(
        base_compressor=EMeansDiversityCompressor(embeddings=emb, top_n=4, embedding_cache=EmbeddingCache()),
        base_retriever=store.as_retriever(search_kwargs={"k": 20}),
    )
    out = retriever.invoke(q)
    assert len(out) == 4
    assert {_cluster_of(d) for d in out} == {0, 1, 2, 3}
    assert out[0].page_content == "doc-11"


async def test_contextual_compression_retriever_async() -> None:
    classic = pytest.importorskip("langchain_classic.retrievers")
    from langchain_core.vectorstores import InMemoryVectorStore

    x = blobs(3, 4, dim=16, seed=2)
    docs, emb = make_docs(x)
    store = InMemoryVectorStore(embedding=emb)
    await store.aadd_documents(docs)
    retriever = classic.ContextualCompressionRetriever(
        base_compressor=EMeansDiversityCompressor(embeddings=emb, top_n=3),
        base_retriever=store.as_retriever(search_kwargs={"k": 12}),
    )
    out = await retriever.ainvoke(_query_near(x, 5, emb))
    assert {_cluster_of_4(d) for d in out} == {0, 1, 2}


def _cluster_of_4(doc: Document) -> int:
    return int(doc.page_content.split("-")[1]) // 4
