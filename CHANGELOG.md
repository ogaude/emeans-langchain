# Changelog

All notable changes to this project are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and the project uses
[Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.1.0] - unreleased

### Added

- `EMeansClusteringFilter`: drop-in replacement for langchain-community's
  `EmbeddingsClusteringFilter` (same parameters, defaults and selection rules), clustering with
  e-means; parity tests against the original.
- `EMeansDiversityCompressor`: diversity reranker for `ContextualCompressionRetriever`, reusing
  vectors from document metadata and an optional `EmbeddingCache`.
- `EMeansDedupTransformer`: ingest-time near-duplicate removal (e-means blocking, FP32 cosine
  check), `keep="first" | "longest"`, `mode="report"`, `find_duplicates()` /
  `find_duplicates_vectors()`, incremental ingestion against `ReferenceVectors` or a LangChain
  `VectorStore`, re-splitting of oversized clusters and memory-bounded similarity blocks.
- Backends: CPU e-means from faiss-cpu (default), GPU through `emeans-rocm` (`[rocm]`) or stock
  faiss e-means with torch (`[gpu]`); `device`, `precision`, `init`, `nepochs`, and `deterministic` (clustering filter and dedup).
- `python -m emeans_langchain.env`: sanitised platform manifest for bug reports and benchmarks.
- `device="auto"` moves to the GPU at `n * k >= 1e6` (`gpu_threshold`), from GPU measurements
  on an RX 9060 XT; retrieval-sized inputs stay on the CPU.
- The duplicate check with `neighbor_clusters >= 1` compares candidates with matrix products and
  resolves the leader rule only over rows that have candidates (same result as the row-by-row
  rule; 1M rows: 100 s instead of 244 s on a 10-core CPU). When e-means runs on the GPU, the
  candidate similarities are computed there too (1M rows: 9 s instead of 112 s).
- `neighbor_clusters` defaults to 2 (was 1): it finds about half of the exact comparison's drops
  that 1 misses, for 0 to 12% more time (measured on 1M synthetic rows and on real chunks).
- Benchmark scripts (`benchmarks/`) with JSONL results and a generated `BENCHMARKS.md`.

[Unreleased]: https://github.com/ogaude/emeans-langchain/compare/v0.1.0...HEAD
[0.1.0]: https://github.com/ogaude/emeans-langchain/releases/tag/v0.1.0
