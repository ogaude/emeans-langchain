"""Remove near-duplicate chunks before indexing, audit first, then ingest incrementally."""

from langchain_core.documents import Document
from langchain_core.embeddings import DeterministicFakeEmbedding
from langchain_core.vectorstores import InMemoryVectorStore

from emeans_langchain import EMeansDedupTransformer

embeddings = DeterministicFakeEmbedding(size=256)
chunks = [
    Document(page_content="Rotate API keys every 90 days.", metadata={"source": "policy.md"}),
    Document(page_content="Rotate API keys every 90 days.", metadata={"source": "policy-copy.md"}),
    Document(page_content="Backups run nightly at 02:00 UTC.", metadata={"source": "ops.md"}),
]

dedup = EMeansDedupTransformer(embeddings=embeddings, threshold=0.92)
report = dedup.find_duplicates(chunks)
for drop in report.drops:
    print(f"chunk {drop.index} duplicates chunk {drop.kept_index} (cosine {drop.score:.3f})")

unique = dedup.transform_documents(chunks)
store = InMemoryVectorStore(embedding=embeddings)
store.add_documents(unique)
print("indexed:", [d.metadata["source"] for d in unique])
print("provenance:", unique[0].metadata.get("emeans_duplicates"))

# Next batch: compare with what is already indexed too.
incremental = EMeansDedupTransformer(embeddings=embeddings, reference=store)
new_batch = [
    Document(page_content="Backups run nightly at 02:00 UTC.", metadata={"source": "ops-v2.md"}),
    Document(page_content="On-call rotation changes every Monday.", metadata={"source": "oncall.md"}),
]
print("new chunks kept:", [d.metadata["source"] for d in incremental.transform_documents(new_batch)])
