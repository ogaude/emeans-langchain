from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

from emeans_langchain import env


def test_secrets_and_identity_never_appear(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    secret = "sk-FAKE-SECRET-4f9c2b7e"
    monkeypatch.setenv("OPENAI_API_KEY", secret)
    monkeypatch.setenv("MY_PASSWORD", secret)
    monkeypatch.setenv("OMP_NUM_THREADS", "4")
    fake_home = tmp_path / "home" / "alice-private"
    monkeypatch.setenv("HOME", str(fake_home))
    monkeypatch.setattr(env.getpass, "getuser", lambda: "alice-private")
    monkeypatch.setattr(env.socket, "gethostname", lambda: "alice-laptop.example.lan")
    monkeypatch.setattr(env.socket, "getfqdn", lambda: "alice-laptop.example.lan")
    monkeypatch.setattr(env.platform, "node", lambda: "alice-laptop.example.lan")
    # An allowlisted variable that happens to contain a home path is still scrubbed.
    monkeypatch.setenv("PYTORCH_HIP_ALLOC_CONF", f"{fake_home}/cache")

    manifest = env.collect_env("rig-a", include_gpu=False)
    text = json.dumps(manifest)
    assert secret not in text
    assert "OPENAI_API_KEY" not in text and "MY_PASSWORD" not in text
    assert "alice-private" not in text and "alice-laptop" not in text
    assert manifest["env"] == {"OMP_NUM_THREADS": "4", "PYTORCH_HIP_ALLOC_CONF": "~/cache"}
    assert manifest["host_alias"] == "rig-a"


def test_manifest_fields() -> None:
    manifest = env.collect_env(include_gpu=False)
    for key in ("os", "cpu", "gpu", "python", "packages", "blas", "timestamp_utc", "emeans_langchain_git_sha"):
        assert key in manifest
    assert manifest["host_alias"]
    assert "langchain-core" in manifest["packages"] and "numpy" in manifest["packages"]
    assert manifest["os"]["virtualization"] in ("wsl", "container", "bare-metal-or-vm")


def test_sanitize_nested() -> None:
    pairs = [("/home/bob", "~"), ("bob", "<user>")]
    assert env.sanitize({"a": ["/home/bob/x", {"bob": 1}]}, pairs) == {"a": ["~/x", {"<user>": 1}]}


def test_cli_prints_json() -> None:
    out = subprocess.run(
        [sys.executable, "-m", "emeans_langchain.env", "--alias", "ci", "--no-gpu"],
        capture_output=True,
        text=True,
        check=True,
    )
    assert json.loads(out.stdout)["host_alias"] == "ci"


def test_git_sha_not_taken_from_an_unrelated_parent_repository(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    outer = tmp_path / "private-project"
    pkg = outer / ".venv" / "lib" / "site-packages" / "emeans_langchain"
    pkg.mkdir(parents=True)
    (outer / ".git").mkdir()
    monkeypatch.setattr(env, "__file__", str(pkg / "env.py"))
    called = []
    monkeypatch.setattr(env, "_run", lambda *cmd: called.append(cmd) or "deadbeef")
    monkeypatch.setattr(env, "_direct_url", lambda dist: None)
    assert env._own_git_sha() is None
    assert called == []
