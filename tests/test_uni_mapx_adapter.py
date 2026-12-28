"""Offline checks of the Uni-MapX-Arena runner (no simulator, no model calls)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from rua_arena.harness.external_adapters import run_uni_mapx_arena as runner
from rua_arena.harness.harness_api import CANONICAL_SPLITS

MANIFEST = Path(__file__).resolve().parent.parent / "manifests" / "public_v5.json"

# Stands in for the external checkout: records requests, passes every Dev trial.
FAKE_HARNESS = '''
from rua_arena.harness.harness_api import BaseHarness, SimClient

CALLS = []


class Host(SimClient):
    def __init__(self, url, secret, layouts, out):
        super().__init__(url, secret)

    def post(self, endpoint, payload=None, *, privileged=False):
        CALLS.append((endpoint, dict(payload or {})))
        return {"steps": 1, "final": {"success": True, "score": 100.0}}


class ArenaHarness(BaseHarness):
    name = "Uni-MapX-Arena"

    def __init__(self, *, planned, distinct, **kwargs):
        super().__init__(**kwargs)

    def act_episode(self, sim, layout, artifact_dir, *, allow_write, step_budget=35):
        if allow_write:
            (artifact_dir / "strategy.md").write_text("practiced")
'''


def test_every_family_has_dev_pool_and_canonical_splits() -> None:
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    assert len(manifest["tasks"]) == 30
    for task in manifest["tasks"]:
        rows = runner.family_layouts(manifest, task)
        assert {x["subset"] for x in rows} == set(CANONICAL_SPLITS)
        assert next(x for x in rows if x["subset"] == "Dev") and runner.layout_slot(rows[0]) == 0
        assert all(runner.layout_slot(x) == 0 for x in rows if x["subset"] != "Dev")


def test_runner_drives_official_lifecycle(tmp_path, monkeypatch) -> None:
    package = tmp_path / "ext" / "Uni-MapX-Arena" / "umxa"
    package.mkdir(parents=True)
    (package / "__init__.py").write_text("")
    (package / "harness.py").write_text(FAKE_HARNESS)
    monkeypatch.setattr(runner, "CHECKOUT", package.parent)
    monkeypatch.setattr("sys.path", list(__import__("sys").path))
    out = tmp_path / "out"
    assert runner.main(["--tasks", "H03_unfold_basket", "--out", str(out)]) == 0
    import umxa.harness as fake

    resets = [body for endpoint, body in fake.CALLS if endpoint == "/reset"]
    assert [b["subset"] for b in resets if not b["allow_evaluate"]] == list(CANONICAL_SPLITS)
    assert all(b["subset"] == "Dev" for b in resets if b["allow_evaluate"])
    summary = json.loads((out / "H03_unfold_basket" / "dev_rsi_summary.json").read_text())
    assert summary["harness"] == "Uni-MapX-Arena" and summary["model"] == runner.DEFAULT_MODEL
    assert list(summary["freeze_sha256"]) == ["strategy.md"]
    with pytest.raises(FileExistsError):
        runner.main(["--tasks", "H03_unfold_basket", "--out", str(out)])


def test_missing_checkout_is_reported(tmp_path, monkeypatch, capsys) -> None:
    monkeypatch.setattr(runner, "CHECKOUT", tmp_path / "absent")
    with pytest.raises(SystemExit):
        runner.main(["--out", str(tmp_path / "out")])
    assert "RUA_EXTERNAL_HARNESS_DIR" in capsys.readouterr().err
