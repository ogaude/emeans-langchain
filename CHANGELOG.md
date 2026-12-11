# Changelog

All notable changes to this project are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and the project uses
[Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.2.1] - 2026-12-11

### Changed

- Requires `emeans-core>=0.2.6,<0.3` (was `>=0.2.4,<0.3`), also for `[rocm]`.
- Docs: the README's engine figures (backend, first GPU fit, threads, torch import order) are those
  measured with emeans-core 0.2.6.

### Fixed

- `EMeansDedupTransformer` could still keep exact duplicates at `threshold=1.0` (or within about
  1e-6 of it) when one value dominates the vector, in its own check and against a reference
  (`ReferenceVectors` or a `VectorStore`): normalising such a vector leaves its norm slightly below 1.
  Fixed by emeans-core 0.2.6. The score reported for such a copy can be below the threshold, by up to
  about 2e-6.

## [0.2.0] - 2026-12-09

Tagged but not published on PyPI: 0.2.1 is the first 0.2 release there and includes these changes.

### Added

- `device="gpu"` (any GPU torch sees) and `device="rocm"` (an AMD GPU only), in the three components.

### Changed

- Requires `emeans-core>=0.2.4,<0.3` (was `>=0.1,<0.2`), also for `[rocm]`. See the
  [emeans-core changelog](https://github.com/ogaude/emeans-core/blob/main/CHANGELOG.md) for what it
  brings, among others: GPU cluster labels stay FP32 when the application enables TF32 products,
  the reason is given when a GPU cannot be used, and the duplicate fix below.
- Under `device="auto"`, a GPU step whose estimated memory exceeds the free GPU memory runs on the CPU
  instead: clustering with `[rocm]` (stock faiss gives no estimate), and the dedup check and its
  neighbour-cluster lookup with either engine.
- A GPU `device` without a usable GPU now also raises for small dedup inputs, which are compared on
  the CPU without clustering (the device was ignored there).
- The first GPU fit of a process takes about 0.23 s longer (emeans-core's GPU selection).
- Docs: BENCHMARKS.md says its results were recorded with emeans-langchain 0.1.0 and points to
  emeans-core's re-run; the README quotes emeans-core's figures for the backend, the first GPU fit
  and the torch import order.

### Deprecated

- `device="cuda"` on an AMD GPU: it still works, with one `FutureWarning` per process. Use `"gpu"`.
  From emeans-core 0.3, `"cuda"` will mean an NVIDIA GPU only.

### Fixed

- `EMeansDedupTransformer` kept some exact duplicates at `threshold=1.0` through rounding, in its own
  check and against a reference (`ReferenceVectors` or a `VectorStore`): emeans-core 0.2.4 decides
  pairs near the threshold by a similarity computed again in float64 (vectors with one
  dominant value needed 0.2.1). Results can change for pairs that close to the threshold, and an input where most pairs are that close takes much longer.

## [0.1.3] - 2026-12-04

### Removed

- The `[gpu]` extra (`torch`). Without a torch already installed it made pip take the PyPI wheel, a
  CUDA build on Linux x86-64, even on AMD machines. NVIDIA users install a CUDA build of torch
  themselves; the stock faiss e-means GPU code is still used when torch sees a GPU (torch is
  detected at run time, as before). `pip install "emeans-langchain[gpu]"` now only warns that the
  extra does not exist and installs no torch.

### Changed

- `[rocm]` now requires `emeans-core[rocm]>=0.1,<0.2` instead of pinning `emeans-rocm` itself, so
  the emeans-rocm range is kept in one place (emeans-core 0.1: `emeans-rocm>=0.2.5,<0.3`, the same
  range as before). The extras now match emeans-core's.

## [0.1.2] - 2026-12-04

### Changed

- Internal: the clustering backend and the duplicate check moved to
  [emeans-core](https://github.com/ogaude/emeans-core), now a dependency (`emeans-core>=0.1,<0.2`);
  results unchanged. The public API, parameters and defaults are the same, and the results (kept
  documents, absorbers, scores, cluster ids, metadata) are bit-identical to 0.1.1 on the CPU.
  `faiss-cpu` comes through emeans-core instead of directly, which also bounds it to `<2` and
  numpy to `<3`.
- `DedupReport`, `DuplicateDrop`, `ReferenceVectors` and `EmbeddingCache` are now emeans-core's
  classes, re-exported under the same names (their module, repr and pickles name `emeans_core`).
  `emeans_langchain.env` keeps `collect_env`, `main` and `sanitize`; its module constants
  (`ENV_ALLOWLIST`, `PACKAGES`) moved to `emeans_core.env`.
- With `keep="longest"`, a `lengths` whose count differs from the rows now raises a `ValueError`
  that says so (0.1.1 raised numpy's "all keys need to be the same shape").
- All log messages, emeans-langchain's own warnings included, now come from the `emeans_core`
  logger (was `emeans_langchain`); the active-backend message starts with "emeans-core backend". The `device="cuda"` error without a GPU now says to install a CUDA
  or ROCm build of torch, and the dedup transformer's k-clamp warning starts with "dedup:".
- `python -m emeans_langchain.env` also records emeans-core's version and source commit
  (`emeans_core_git_sha`).
- Benchmarks: the engine-level workloads (dedup on synthetic vectors, backend, seeding defaults)
  moved to emeans-core; their results are unchanged.
- README: the GPU install example names the RX 9060 series (gfx1200), not every RX 9000 card.
- BENCHMARKS.md backend section: CPU fits from the CPU-only run and from the GPU run (whose
  process had imported torch first, which slowed its CPU fits of 500 to 5,000 rows) are shown in
  separate columns, each speed-up uses one run only, and the cold-start rows name their run. The
  README's backend figures say which run they come from, and it advises importing faiss before
  torch. Same records as before.
- Package metadata and LICENSE name the author as Olivier Gaude (was the username `ogaude`).

## [0.1.1] - 2026-12-04

First release on PyPI. 0.1.0 was only uploaded to TestPyPI as a release rehearsal; 0.1.1 adds a
recorded comparison behind the small-input `init` / `nepochs` defaults (`init` benchmark workload
and its section in `BENCHMARKS.md`) and is otherwise the same code.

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
- The duplicate check compares candidates with matrix products and resolves the leader rule only
  over rows that have candidates, with the same result as the row-by-row rule (1M rows, d=1024,
  1 neighbour: 91 s on a 10-core CPU, 244 s with a row-by-row check). When e-means runs on the
  GPU, the candidate similarities are computed there too (same input: 9 s; 21 s with the products
  on the CPU, 112 s row by row).
- The duplicate check stays fast and memory-bounded on piles of identical or near-identical
  chunks, and stays exact when the host process enables reduced-precision GPU matrix products
  (TF32, bf16): pairs near the threshold are confirmed in FP32 on the CPU. Input normalisation
  works in row chunks, so it needs no whole-matrix temporaries.
- `neighbor_clusters` defaults to 2: it finds about half of the exact comparison's drops that 1
  misses, for 3 to 11% more time on 1M synthetic rows (CPU and GPU) and no measurable difference
  on real chunks.
- Benchmark scripts (`benchmarks/`) with JSONL results and a generated `BENCHMARKS.md`, including
  the partition quality of the small-input `init` / `nepochs` defaults.

[Unreleased]: https://github.com/ogaude/emeans-langchain/compare/v0.2.1...HEAD
[0.2.1]: https://github.com/ogaude/emeans-langchain/compare/v0.2.0...v0.2.1
[0.2.0]: https://github.com/ogaude/emeans-langchain/compare/v0.1.3...v0.2.0
[0.1.3]: https://github.com/ogaude/emeans-langchain/compare/v0.1.2...v0.1.3
[0.1.2]: https://github.com/ogaude/emeans-langchain/compare/v0.1.1...v0.1.2
[0.1.1]: https://github.com/ogaude/emeans-langchain/releases/tag/v0.1.1
