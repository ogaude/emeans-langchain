"""Run emeans-langchain benchmarks and append self-describing JSON lines.

Workloads that run through this package's components: dedup on a real chunked corpus, the
diversity reranker and the clustering filter. The engine-level workloads (dedup on synthetic
vectors, the e-means backend, the small-input seeding defaults) moved to emeans-core with the
engine; their earlier results stay in ``benchmarks/results/`` and in BENCHMARKS.md.

Examples::

    # CPU, everything that fits a laptop (writes benchmarks/results/<date>_<alias>.jsonl)
    python benchmarks/run.py --alias my-laptop --device cpu all

    # GPU (on a machine with a ROCm or CUDA torch): every precision
    python benchmarks/run.py --alias rx9060xt --device cuda --precisions fp32,bf16,fp16 dedup-real rerank

Each line holds the sanitised platform manifest, the run parameters, timing statistics,
peak memory and quality metrics. ``python benchmarks/report.py`` turns the files into
BENCHMARKS.md.
"""

from __future__ import annotations

import argparse
import sys
import time
import traceback
from pathlib import Path
from typing import Any

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import data as bench_data
import emeans_core
import harness

from emeans_langchain import EMeansDedupTransformer
from emeans_langchain.env import collect_env

WORKLOADS = ("dedup-real", "rerank", "filter")


def _dedup_params(t: EMeansDedupTransformer, n: int, d: int, **extra: Any) -> dict[str, Any]:
    return {
        "device": t.device,
        "precision": t.precision,
        "normalize": t.normalize,
        "num_clusters": t.num_clusters,
        "k_rule": "round(sqrt(n))" if t.num_clusters is None else "fixed",
        "nepochs": t.nepochs,
        "nepochs_rule": "None -> 20 if n*k <= 1e7 else 5",
        "tolerance": "n/a (e-means runs a fixed epoch budget)",
        "init": t.init,
        "seed": t.seed,
        "threshold": t.threshold,
        "max_cluster_size": t.max_cluster_size,
        "neighbor_clusters": t.neighbor_clusters,
        "batch_size": t.block_size,
        "keep": t.keep,
        "n": n,
        "d": d,
        **extra,
    }


def _record(args: argparse.Namespace, manifest: dict[str, Any], workload: str, **fields: Any) -> None:
    harness.write_record(args.out, {"workload": workload, "manifest": manifest, **fields})
    status = fields.get("status", "ok")
    params = fields.get("params", {})
    timing = fields.get("timing", {}).get("end_to_end_ms") or {}
    print(
        f"[{workload}] {status} n={params.get('n')} d={params.get('d')} dev={params.get('device')} "
        f"prec={params.get('precision')} median={timing.get('median', float('nan')):.1f} ms",
        flush=True,
    )


def _fit_info_ns(report: Any) -> int | None:
    value = report.info.get("train_ns") if hasattr(report, "info") else None
    return int(value) if value is not None else None


def run_dedup_real(args: argparse.Namespace, manifest: dict[str, Any]) -> None:
    corpus = bench_data.corpus(seed=args.seed)
    truth = bench_data.true_duplicates(corpus)
    lengths = [len(t) for t in corpus.texts]
    configs: list[dict[str, Any]] = [
        {"label": "exact (one cluster)", "num_clusters": 1, "neighbor_clusters": 0, "max_cluster_size": 10**9},
        {
            "label": "blocked sqrt(n), 0 neighbours",
            "num_clusters": None,
            "neighbor_clusters": 0,
            "max_cluster_size": 1024,
        },
        {
            "label": "blocked sqrt(n), 1 neighbour",
            "num_clusters": None,
            "neighbor_clusters": 1,
            "max_cluster_size": 1024,
        },
        {
            "label": "blocked sqrt(n), 2 neighbours",
            "num_clusters": None,
            "neighbor_clusters": 2,
            "max_cluster_size": 1024,
        },
    ]
    for threshold in args.thresholds:
        exact_t = EMeansDedupTransformer(
            device="cpu", threshold=threshold, num_clusters=1, neighbor_clusters=0, max_cluster_size=10**9
        )
        exact = {drop.index for drop in exact_t.find_duplicates_vectors(corpus.x, lengths=lengths).drops}
        for cfg in configs:
            for precision in args.precisions:
                if args.device == "cpu" and precision != "fp32":
                    continue
                if cfg["num_clusters"] == 1 and precision != "fp32":
                    continue  # exact path does not cluster
                kwargs = {k: v for k, v in cfg.items() if k != "label"}
                t = EMeansDedupTransformer(
                    device=args.device, precision=precision, seed=args.seed, threshold=threshold, **kwargs
                )
                n, d = corpus.x.shape
                params = _dedup_params(t, n, d, config=cfg["label"], dataset=corpus.source)
                try:
                    report, measured = harness.measure(
                        lambda t=t: t.find_duplicates_vectors(corpus.x, lengths=lengths),
                        device=args.device,
                        warmup=args.warmup,
                        repeats=args.repeats,
                        compute_ns=_fit_info_ns,
                    )
                    dropped = {drop.index for drop in report.drops}
                    strict = sum(
                        1
                        for drop in report.drops
                        if bench_data.overlap_ratio(corpus, drop.index, drop.kept_index) >= bench_data.DUPLICATE_OVERLAP
                    )
                    loose = sum(
                        1
                        for drop in report.drops
                        if bench_data.overlap_ratio(corpus, drop.index, drop.kept_index) >= 0.5
                    )
                    quality = {
                        "drops": len(dropped),
                        "true_duplicates": len(truth),
                        "precision": strict / len(dropped) if dropped else 1.0,
                        "precision_overlap_ge_0.5": loose / len(dropped) if dropped else 1.0,
                        "recall": len(dropped & truth) / len(truth) if truth else 1.0,
                        "share_of_exact_drops": len(dropped & exact) / len(exact) if exact else 1.0,
                        "num_clusters": report.num_clusters,
                        "backend_used": report.backend,
                    }
                    _record(args, manifest, "dedup-real", params=params, quality=quality, status="ok", **measured)
                except Exception as error:
                    _record(args, manifest, "dedup-real", params=params, status="error", error=_err(error))


def run_rerank(args: argparse.Namespace, manifest: dict[str, Any]) -> None:
    from langchain_core.documents import Document

    from emeans_langchain import EMeansDiversityCompressor

    rng = np.random.default_rng(args.seed)
    for d in (384, 768):
        for n in (20, 50, 100):
            queries = 50
            batches = []
            for _ in range(queries):
                centers = rng.standard_normal((5, d)).astype(np.float32)
                x = centers[rng.integers(0, 5, n)] + 0.5 * rng.standard_normal((n, d)).astype(np.float32)
                docs = [Document(page_content=f"d{i}", metadata={"embedding": v.tolist()}) for i, v in enumerate(x)]
                batches.append((docs, rng.standard_normal(d).astype(np.float32).tolist()))

            class _Query:
                def __init__(self, vector: list[float]) -> None:
                    self.vector = vector

                def embed_query(self, text: str) -> list[float]:
                    return self.vector

            for top_n in (4,):
                compressor = EMeansDiversityCompressor(top_n=top_n, device=args.device)
                state = {"i": 0}

                def one(
                    compressor: EMeansDiversityCompressor = compressor,
                    state: dict[str, int] = state,
                    batches: list[Any] = batches,
                ) -> Any:
                    docs, q = batches[state["i"] % len(batches)]
                    state["i"] += 1
                    compressor.embeddings = _Query(q)  # type: ignore[assignment]
                    return compressor.compress_documents(docs, "q")

                params = {
                    "device": args.device,
                    "precision": "fp32",
                    "n": n,
                    "d": d,
                    "top_n": top_n,
                    "num_clusters": top_n,
                    "normalize": True,
                    "init": "auto (k-means++)",
                    "nepochs": "auto (20)",
                    "seed": compressor.seed,
                    "queries": queries,
                    "note": "per-query latency; vectors precomputed in metadata (no embedding time)",
                }
                try:
                    _, measured = harness.measure(one, device=args.device, warmup=5, repeats=max(args.repeats, queries))
                    _record(args, manifest, "rerank", params=params, status="ok", **measured)
                except Exception as error:
                    _record(args, manifest, "rerank", params=params, status="error", error=_err(error))


def run_filter(args: argparse.Namespace, manifest: dict[str, Any]) -> None:
    from langchain_community.document_transformers import EmbeddingsClusteringFilter
    from langchain_core.documents import Document
    from sklearn.metrics import adjusted_rand_score

    from emeans_langchain import EMeansClusteringFilter

    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from tests.conftest import KeyedEmbeddings, blobs

    for n, k in ((100, 5), (1000, 10), (10000, 50)):
        d = 384
        x = blobs(k, n // k, dim=d, spread=0.04, seed=args.seed)  # noise norm about 0.8 vs unit centres
        texts = [f"t{i}" for i in range(len(x))]
        emb = KeyedEmbeddings({t: v.tolist() for t, v in zip(texts, x, strict=True)})
        docs = [Document(page_content=t) for t in texts]
        truth = np.repeat(np.arange(k), n // k)
        for name, impl in (
            ("emeans-langchain EMeansClusteringFilter", EMeansClusteringFilter),
            ("langchain-community EmbeddingsClusteringFilter (sklearn KMeans)", EmbeddingsClusteringFilter),
        ):
            f = impl(embeddings=emb, num_clusters=k, num_closest=1, sorted=True)
            params = {"implementation": name, "n": n, "d": d, "num_clusters": k, "num_closest": 1, "seed": 42}
            params["device"] = "cpu"
            params["precision"] = "fp32"
            try:
                out, measured = harness.measure(
                    lambda f=f, docs=docs: f.transform_documents(docs),
                    device="cpu",
                    warmup=args.warmup,
                    repeats=args.repeats,
                )
                picked = sorted(int(dd.page_content[1:]) for dd in out)
                quality = {"selected": picked, "clusters_covered": len({int(truth[i]) for i in picked})}
                _record(args, manifest, "filter", params=params, quality=quality, status="ok", **measured)
            except Exception as error:
                _record(args, manifest, "filter", params=params, status="error", error=_err(error))
        # partition agreement between the two clusterings on the same input
        from sklearn.cluster import KMeans

        ours = emeans_core.fit(x, k, spherical=True, seed=42, device="cpu").labels
        theirs = KMeans(n_clusters=k, random_state=42).fit(x).labels_
        quality = {
            "ari_emeans_vs_sklearn": float(adjusted_rand_score(ours, theirs)),
            "ari_emeans_vs_truth": float(adjusted_rand_score(truth, ours)),
            "ari_sklearn_vs_truth": float(adjusted_rand_score(truth, theirs)),
        }
        params = {
            "implementation": "agreement",
            "n": n,
            "d": d,
            "num_clusters": k,
            "device": "cpu",
            "precision": "fp32",
        }
        _record(args, manifest, "filter-agreement", params=params, quality=quality, status="ok")


def _err(error: BaseException) -> dict[str, str]:
    return {"type": type(error).__name__, "message": str(error)[:500], "trace": traceback.format_exc()[-1500:]}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("workloads", nargs="+", choices=(*WORKLOADS, "all"))
    parser.add_argument("--alias", required=True, help="host alias recorded instead of the hostname")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--precisions", default="fp32", help="comma list of fp32,bf16,fp16")
    parser.add_argument("--thresholds", default="0.92,0.95", help="dedup-real cosine thresholds")
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args(argv)
    if args.repeats < 5:
        parser.error("--repeats must be >= 5 (methodology)")
    args.precisions = [p.strip() for p in args.precisions.split(",") if p.strip()]
    args.thresholds = [float(v) for v in args.thresholds.split(",")]
    args.out = args.out or harness.default_output(args.alias)
    manifest = collect_env(args.alias, include_gpu=args.device == "cuda")
    manifest["run_started_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    workloads = WORKLOADS if "all" in args.workloads else tuple(args.workloads)
    runners = {
        "dedup-real": run_dedup_real,
        "rerank": run_rerank,
        "filter": run_filter,
    }
    failed = 0
    for workload in workloads:
        try:
            runners[workload](args, manifest)
        except Exception as error:  # keep going: one broken workload must not hide the others
            failed += 1
            _record(args, manifest, workload, params={}, status="error", error=_err(error))
    print(f"results appended to {args.out}")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
