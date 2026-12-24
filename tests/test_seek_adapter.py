"""Offline checks of the SEEK adapter's step accounting and motion bridge (no simulator, no model calls)."""
from __future__ import annotations

import importlib.util
import re
import sys
from pathlib import Path

import pytest

np = pytest.importorskip("numpy")
pytest.importorskip("PIL")
pytest.importorskip("scipy")

ADAPTER = Path(__file__).resolve().parent.parent / "rua_arena" / "harness" / "external_adapters" / "run_seek_roborsigen.py"


class FakeSim:
    """The parts of agent_env.py the adapter relies on: every command costs one step, also a failed one."""

    def __init__(self, arms, unreachable=(), blocked_at_mm=None):
        self.arms, self.unreachable, self.blocked_at_mm = list(arms), set(unreachable), blocked_at_mm
        self.steps, self.calls = 0, []

    def __call__(self, endpoint, path, body, timeout=300.0):
        if path == "/reset":
            state = {arm: dict(x=0.0, y=0.0, z=0.3, roll=0.0, pitch=0.0, yaw=0.0, opening_cm=8.0) for arm in self.arms}
            return dict(arms=self.arms, instruction="Task.", state=state)
        if path == "/ping":
            return dict(ok=True, steps_used=self.steps)
        self.calls.append((path, body["arm"]))
        self.steps += 1
        if path == "/move" and body["arm"] in self.unreachable:
            return dict(error="internal_server_error")
        reply = dict(state={}, steps_used=self.steps, blocked=False)
        if path == "/move" and self.blocked_at_mm is not None:
            reply.update(blocked=True, track_err_mm=self.blocked_at_mm)
        return reply


def load_bridge():
    if str(ADAPTER.parent.parent) not in sys.path:
        sys.path.insert(0, str(ADAPTER.parent.parent))
    spec = importlib.util.spec_from_file_location("run_seek_roborsigen", ADAPTER)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    worker = module._WORKER_SCRIPT
    start, end = worker.index("def _http_post("), worker.index("\nt0 = time.time()\nenv = ")
    imports = re.search(r"import base64.*?from scipy[^\n]*\n", worker, re.S).group(0)
    space = {"ARM_WORKSPACE_GUIDANCE": "Keep the arms uncrossed."}
    exec(compile(imports + worker[start:end], "seek_worker", "exec"), space)
    return space


def make(arms, **options):
    space = load_bridge()
    sim = space["_http_post"] = FakeSim(arms, **options)
    env = space["RoboRSIGenSeekEnv"]("http://sim", {}, 35, None)
    env.reset()
    return space, sim, env


def row(left=(0, 0, 0.3), right=(0, 0, 0.3), left_grip=1.0, right_grip=1.0):
    return dict(
        left_ee_pose=[*left, 1.0, 0.0, 0.0, 0.0], right_ee_pose=[*right, 1.0, 0.0, 0.0, 0.0],
        left_ee_joint_state=[left_grip], right_ee_joint_state=[right_grip],
    )


def test_native_steps_are_the_ones_the_simulator_charged():
    _, sim, env = make(["left", "right"])
    assert env.take_action(row((0.1, 0, 0.3), (0.2, 0, 0.3), 0.0, 0.0), row()) is None
    assert sim.calls == [("/move", "left"), ("/gripper", "left"), ("/move", "right"), ("/gripper", "right")]
    assert env.steps == 4


def test_small_corrections_are_executed():
    _, sim, env = make(["right"])
    env.take_action(row(right=(0.002, 0, 0.3)), row())
    assert sim.calls == [("/move", "right")]
    env.take_action(row(), row())
    assert env.steps == 1


def test_unreachable_target_is_reported_and_the_episode_goes_on():
    _, sim, env = make(["right"], unreachable=["right"])
    event = env.take_action(row(right=(0.9, 0, 0.3), right_grip=0.0), row())
    assert event["type"] == "command_failed" and event["skipped"] == ["right gripper"]
    assert env.steps == 1 and not env.is_episode_end()


def test_profile_describes_only_this_robot():
    space = load_bridge()
    single = space["robot_profile"](["right"], 35, False)
    assert "Only the right arm exists" in single["strategy"] and "35 native steps" in single["execution"]
    assert single["policy_ends_episode"] is True
    assert set(single["tool_geometry"]) == {"frame", "finger_direction"}
    assert "Only the" not in space["robot_profile"](["left", "right"], 35, False)["strategy"]


def test_a_hand_that_arrived_is_not_reported_as_stopped_short():
    both = row((0, 0, 0.34), (0, 0, 0.34)), row()
    _, sim, env = make(["left", "right"], blocked_at_mm=2.0)
    assert env.take_action(*both) is None and len(sim.calls) == 2
    _, sim, env = make(["left", "right"], blocked_at_mm=60.0)
    event = env.take_action(*both)
    assert event["type"] == "motion_incomplete" and event["skipped"] == ["right move"]


def test_task_text_reaches_seek_through_its_configuration():
    text = ADAPTER.read_text(encoding="utf-8")
    assert 0 < text.index("official_task_prompt=env.instruction") < text.index("\nmodel = Model({")
