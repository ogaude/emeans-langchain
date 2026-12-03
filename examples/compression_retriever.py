"""Diversity reranking inside a ContextualCompressionRetriever (langchain-classic)."""

from langchain_classic.retrievers import ContextualCompressionRetriever
from langchain_core.documents import Document
from langchain_core.embeddings import DeterministicFakeEmbedding
from langchain_core.vectorstores import InMemoryVectorStore

from emeans_langchain import EmbeddingCache, EMeansDiversityCompressor

embeddings = DeterministicFakeEmbedding(size=256)
store = InMemoryVectorStore(embedding=embeddings)
store.add_documents([Document(page_content=f"note {i} about topic {i % 5}") for i in range(40)])

retriever = ContextualCompressionRetriever(
    base_compressor=EMeansDiversityCompressor(embeddings=embeddings, top_n=4, embedding_cache=EmbeddingCache()),
    base_retriever=store.as_retriever(search_kwargs={"k": 20}),
)
for doc in retriever.invoke("topic 3"):
    print(doc.metadata["emeans_cluster_id"], round(doc.metadata["emeans_query_similarity"], 3), doc.page_content)
