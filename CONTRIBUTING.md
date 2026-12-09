# Contributing

## Tests on a CPU

```bash
uv sync --inexact            # Python 3.12 by default (.python-version); dev tools included
uv run pytest                # unit tests with fake embeddings; no network, no GPU
uv run ruff format --check src tests benchmarks && uv run ruff check src tests benchmarks
uv run mypy
```

`--inexact` keeps a GPU torch build that you installed yourself (plain `uv sync` removes it).

emeans-core comes from PyPI (the locked version). To work on both at once, clone it next to this
repository (`../emeans-core`), install it over the locked version and run without syncing, which
would put the PyPI one back:

```bash
uv pip install -e ../emeans-core
uv run --no-sync pytest
```

The engine's GPU tests live in emeans-core; this repository has one GPU smoke test (`-m gpu`,
skipped without a GPU). CI runs the CPU suite on Python 3.11
and 3.14, each with the oldest supported (`1.0.0`) and the latest `langchain-core`.

## GPU tests and benchmarks

On a machine with a ROCm (or CUDA) build of torch:

```bash
uv sync --group bench --inexact                    # --inexact keeps the GPU torch build installed
uv pip install -e ".[rocm]"                       # AMD (emeans-core[rocm]); skip for NVIDIA (stock faiss e-means)
uv run --no-sync python benchmarks/run.py --alias <host-alias> --device cuda --precisions fp32,bf16,fp16 \
    dedup-real rerank                              # on AMD, device="cuda" gives one FutureWarning
uv run --no-sync python benchmarks/report.py     # regenerates BENCHMARKS.md
```

The engine's GPU tests and its benchmarks (dedup on synthetic vectors, the e-means backend, the
small-input seeding defaults) live in emeans-core with the engine. Their earlier results, made
here, stay in `benchmarks/results/` and in `BENCHMARKS.md`.

Results are appended to `benchmarks/results/<date>_<host-alias>.jsonl`, one line per run with
the sanitised platform manifest. Pick an alias that does not identify you. The real-corpus
workload downloads public-domain books into `benchmarks/data/` (git-ignored) and embeds them on
the CPU with fastembed the first time.

Never edit `BENCHMARKS.md` by hand, and never add numbers that were not measured.

## Changes

Small commits with clear messages; update `CHANGELOG.md` under *Unreleased*.
