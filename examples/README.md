# Examples

Runnable without an API key: they use LangChain's `DeterministicFakeEmbedding`, so the
clusters are meaningless but the pipelines are real. Swap in your own embeddings model.

```bash
uv run python examples/dedup_ingest.py
uv run python examples/compression_retriever.py   # needs langchain-classic (dev group, or the [examples] extra)
```
