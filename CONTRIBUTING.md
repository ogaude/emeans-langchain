# Contributing

## Tests on a CPU

```bash
uv sync                      # Python 3.12 by default (.python-version); dev tools included
uv run pytest                # unit tests with fake embeddings; no network, no GPU
uv run ruff format --check src tests benchmarks && uv run ruff check src tests benchmarks
uv run mypy
```

Tests marked `gpu` skip themselves when torch sees no GPU. CI runs the CPU suite on Python 3.11
and 3.14, each with the oldest supported (`1.0.0`) and the latest `langchain-core`.

## GPU tests and benchmarks

On a machine with a ROCm (or CUDA) build of torch:

```bash
uv sync --group bench --inexact                    # --inexact keeps the GPU torch build installed
uv pip install "emeans-rocm>=0.2.5,<0.3"         # AMD; skip for NVIDIA (stock faiss e-means)
uv run pytest -m gpu -ra                          # GPU tests (tolerance-based, not bit-exact)
uv run python benchmarks/run.py --alias <host-alias> --device cuda --precisions fp32,bf16,fp16 \
    dedup-synth dedup-real rerank
uv run python benchmarks/report.py               # regenerates BENCHMARKS.md
```

Results are appended to `benchmarks/results/<date>_<host-alias>.jsonl`, one line per run with
the sanitised platform manifest. Pick an alias that does not identify you. The real-corpus
workload downloads public-domain books into `benchmarks/data/` (git-ignored) and embeds them on
the CPU with fastembed the first time.

Never edit `BENCHMARKS.md` by hand, and never add numbers that were not measured.

## Changes

Small commits with clear messages; update `CHANGELOG.md` under *Unreleased*.
