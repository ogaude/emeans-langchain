"""emeans_langchain.env wraps emeans_core.env (tested there) and adds emeans-langchain's own fields."""

from __future__ import annotations

import json
import subprocess
import sys

from emeans_langchain import env


def test_manifest_fields() -> None:
    manifest = env.collect_env(include_gpu=False)
    for key in ("os", "cpu", "gpu", "python", "packages", "blas", "timestamp_utc", "env"):
        assert key in manifest
    assert "emeans_langchain_git_sha" in manifest and "emeans_core_git_sha" in manifest
    for name in ("emeans-langchain", "emeans-core", "langchain-core", "numpy"):
        assert name in manifest["packages"]
    assert manifest["os"]["virtualization"] in ("wsl", "container", "bare-metal-or-vm")


def test_alias() -> None:
    assert env.collect_env("rig-a", include_gpu=False)["host_alias"] == "rig-a"


def test_cli_prints_json() -> None:
    out = subprocess.run(
        [sys.executable, "-m", "emeans_langchain.env", "--alias", "ci", "--no-gpu"],
        capture_output=True,
        text=True,
        check=True,
    )
    manifest = json.loads(out.stdout)
    assert manifest["host_alias"] == "ci" and "emeans-langchain" in manifest["packages"]


def test_import_does_not_load_faiss_torch_or_emeans() -> None:
    code = (
        "import sys, emeans_langchain;"
        "bad=[m for m in sys.modules if m.split('.')[0] in ('faiss','torch','emeans_rocm','triton','sklearn')];"
        "print(','.join(bad))"
    )
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert out.stdout.strip() == ""


def test_public_api_unchanged() -> None:
    import emeans_langchain
    from emeans_langchain.cache import EmbeddingCache

    assert emeans_langchain.__all__ == [
        "DedupReport",
        "DuplicateDrop",
        "EMeansClusteringFilter",
        "EMeansDedupTransformer",
        "EMeansDiversityCompressor",
        "EmbeddingCache",
        "ReferenceVectors",
        "__version__",
    ]
    assert EmbeddingCache is emeans_langchain.EmbeddingCache
