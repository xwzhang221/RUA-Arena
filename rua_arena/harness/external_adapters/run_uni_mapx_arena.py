"""Uni-MapX-Arena campaign runner for RUA-Arena.

Runs a checkout of the Uni-MapX-Arena harness against `agent_env.py` through the
official `run_task_with_harness` lifecycle:
  - Stage 1 (Dev practice): up to K = 6 attempts, starting from an empty policy. A separate
    editor session revises `strategy.md` and `skills.py` after each binary Dev verdict.
  - Stage 2 (frozen transfer): one rollout per canonical split with the SHA-256 frozen,
    read-only policy. Nothing is written back.
  - Calibrated RGB and robot state only. Depth (DA3-GIANT) and masks (SAM 3) are estimated
    from RGB by the harness's own perception server.

Setup, in the environment described by the harness README:
    export RUA_EXTERNAL_HARNESS_DIR=/path/to/external_harnesses   # contains Uni-MapX-Arena/
    export RG_HOST_SECRET=...                                     # same secret as agent_env.py
    export RUA_PERCEPTION_URL=http://127.0.0.1:18214              # harness perception server
    python rua_arena/harness/external_adapters/run_uni_mapx_arena.py \\
      --tasks H03_unfold_basket --sim-url http://127.0.0.1:18200 --out ./eval_outputs/uni_mapx_arena

The harness needs its own host client, which sends the layout hash and host secret in the
`/reset` body, so it runs from this script instead of `rua-arena eval-custom`.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[3]
EXT_DIR = Path(os.environ.get("RUA_EXTERNAL_HARNESS_DIR", str(REPO_ROOT / "external_harnesses")))
CHECKOUT = EXT_DIR / "Uni-MapX-Arena"
DEFAULT_MODEL = "gemini-4-neon-medium"

if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from rua_arena.harness.harness_api import CANONICAL_SPLITS, run_task_with_harness  # noqa: E402


def layout_slot(layout: dict[str, Any]) -> int:
    """Return the slot from the manifest ID, or `paired_id_slot` where there is no ID."""
    if "id" in layout:
        return int(layout["id"].rsplit("__", 1)[1])
    return int(layout["paired_id_slot"])


def family_layouts(manifest: dict[str, Any], task: str) -> list[dict[str, Any]]:
    """Every Dev layout in slot order, followed by the canonical layout of each OOD split."""
    rows = [x for x in manifest["layouts"] if x["task"] == task]
    dev = sorted((x for x in rows if x["subset"] == "Dev"), key=layout_slot)
    ood = [x for x in rows if x["subset"] != "Dev" and layout_slot(x) == 0]
    if not dev or sorted(x["subset"] for x in ood) != sorted(CANONICAL_SPLITS[1:]):
        raise ValueError(f"Missing or duplicate canonical layouts for task={task!r}.")
    return dev + ood


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Evaluate Uni-MapX-Arena on RUA-Arena.")
    ap.add_argument("--sim-url", default="http://127.0.0.1:18200", help="Running agent_env.py HTTP URL")
    ap.add_argument("--suite", type=Path, default=REPO_ROOT / "manifests" / "public_v5.json")
    ap.add_argument("--tasks", default="H03_unfold_basket", help="Comma-separated task keys or 'all'")
    ap.add_argument("--model", default=DEFAULT_MODEL, help="Pinned model identifier")
    ap.add_argument("--stage1-budget", type=int, default=6, choices=range(1, 7))
    ap.add_argument("--out", type=Path, required=True, help="Fresh output directory")
    args = ap.parse_args(argv)

    if not (CHECKOUT / "umxa" / "harness.py").is_file():
        ap.error(f"Uni-MapX-Arena checkout not found at {CHECKOUT}. Set RUA_EXTERNAL_HARNESS_DIR.")
    sys.path.insert(0, str(CHECKOUT))
    from umxa.harness import ArenaHarness, Host

    manifest = json.loads(args.suite.read_text(encoding="utf-8"))
    tasks = list(manifest["tasks"]) if args.tasks == "all" else [t.strip() for t in args.tasks.split(",") if t.strip()]
    for task in tasks:
        layouts = family_layouts(manifest, task)
        out_dir = args.out.resolve() / task
        out_dir.mkdir(parents=True, exist_ok=False)
        harness = ArenaHarness(
            model=args.model,
            effort="medium",
            planned=args.stage1_budget,
            distinct=sum(x["subset"] == "Dev" for x in layouts),
        )
        host = Host(args.sim_url, os.environ.get("RG_HOST_SECRET", ""), layouts, out_dir)
        records = run_task_with_harness(
            harness, host, {"layouts": layouts}, task=task, out_dir=out_dir, stage1_budget=args.stage1_budget
        )
        print(f"{task}: {sum(r['success'] for r in records)}/{len(records)} splits passed", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
