"""The record store for episodes that are graded after they ended, by someone else (agentfly.hooks.records).

The service adds an episode's record under its key; the grader adds the outcome with the group; the trainer takes
complete groups. RL360's stack works this way (agentfly.hooks.rl360.records).
"""

import json

import pytest

from agentfly.agents.rollout.loop.records import episode_record
from agentfly.agents.types import Segment, Trajectory
from agentfly.hooks.records import RecordStore, metrics_of


class Clock:
    def __init__(self):
        self.now = 0.0

    def __call__(self):
        return self.now


def record(turns, subagent_turns=(), key="k"):
    sessions = [{"session_id": 0, "agent": None, "turns": turns, "tool_call_counts": {"delegate": len(subagent_turns)}}]
    sessions += [{"session_id": i + 1, "agent": "engineer", "turns": t, "tool_call_counts": {"bash": t}}
                 for i, t in enumerate(subagent_turns)]
    trajectory = Trajectory(
        segments=[Segment(messages=[{"role": "user", "content": "x"}], session_id=s["session_id"]) for s in sessions],
        num_turns=turns, tool_call_counts={"delegate": len(subagent_turns)}, sessions=sessions, rollout_time_sec=10.0)
    return episode_record(trajectory, {"episode": key, "version": 3})


def store():
    clock = Clock()
    return RecordStore(clock=clock), clock


def grade(s, key, reward, group, size=2, **more):
    s.add_outcome(key, {"reward": reward, "lost": False, "group_id": group, "group_size": size, **more})


def test_a_group_is_handed_over_when_all_its_episodes_are_graded():
    s, _ = store()
    for key, turns in (("a", 2), ("b", 4), ("c", 6)):
        s.add_pending(key, record(turns, key=key))
    grade(s, "a", 1.0, "g1", instance_id="repo__task-1", exit_status="Submitted")
    assert s.take(False, wait=1800)["records"] == []  # g1 has one of its two episodes
    grade(s, "b", 0.0, "g1")
    taken = s.take(False, wait=1800)["records"]
    assert sorted(r["context"]["episode"] for r in taken) == ["a", "b"]
    first = next(r for r in taken if r["context"]["episode"] == "a")
    assert first["reward"] == 1.0 and first["lost"] is False and first["num_turns"] == 2
    assert first["context"] == {"episode": "a", "version": 3, "graded": True, "group_id": "g1",
                                "instance_id": "repo__task-1", "exit_status": "Submitted", "validation": False}
    assert s.take(False, wait=1800)["records"] == []  # "c" still waits for its outcome
    assert s.info()["pending"] == 1


def test_the_outcome_may_arrive_before_the_record():
    s, _ = store()
    grade(s, "a", 1.0, "g", size=1)
    assert s.take(False, wait=1800)["records"] == []
    s.add_pending("a", record(2, key="a"))
    assert [r["reward"] for r in s.take(False, wait=1800)["records"]] == [1.0]


def test_metrics_cover_reward_group_mix_and_lost_episodes(tmp_path):
    s, _ = store()
    outcomes = {"a": ("g1", 1.0), "b": ("g1", 0.0), "c": ("g2", 1.0), "d": ("g2", 1.0), "e": ("g3", 0.0)}
    for key, (group, reward) in outcomes.items():
        s.add_pending(key, record(4, subagent_turns=(10, 20), key=key))
        grade(s, key, reward, group)
    s.add_pending("f", record(40, key="f"))
    s.add_outcome("f", {"lost": True, "reason": "infra_exit", "exit_status": "WorldLost", "group_id": "g3", "group_size": 2})

    out = s.take_metrics(7, str(tmp_path), wait=1800)

    assert out["agent/rollout/episodes"] == 5 and out["agent/rollout/episodes_lost"] == 1
    assert out["agent/rollout/episodes_ungraded"] == 0
    assert out["agent/rollout/reward"] == pytest.approx(3 / 5)
    assert out["agent/rollout/avg_turns"] == 4.0  # the lost episode's 40 turns are in no mean
    assert out["agent/rollout/avg_subagents"] == 2.0 and out["agent/rollout/engineer/avg_turns"] == 15.0
    assert out["agent/rollout/group/num_groups"] == 3
    assert out["agent/rollout/group/frac_mixed"] == pytest.approx(1 / 3)
    assert out["agent/rollout/group/frac_all_pass"] == pytest.approx(1 / 3)
    assert all(isinstance(v, float) for v in out.values())
    written = [json.loads(line) for line in (tmp_path / "step_7.jsonl").read_text().splitlines()]
    assert len(written) == 6 and sum(r["lost"] for r in written) == 1 and all("segments" not in r for r in written)
    assert s.take_metrics(8, str(tmp_path), wait=1800) == {}  # nothing new: nothing reported, no file
    assert not (tmp_path / "step_8.jsonl").exists()


def test_after_the_wait_nothing_is_held_back():
    s, clock = store()
    s.add_pending("a", record(2, key="a"))
    s.add_pending("b", record(4, key="b"))
    grade(s, "a", 1.0, "g", size=8)  # one of eight
    s.add_pending("never", record(6, key="never"))  # its outcome never comes
    s.add_outcome("gone", {"lost": True, "reason": "ended_before_final", "group_id": "g", "group_size": 8})  # no record ever
    clock.now = 1799.0
    assert s.take(False, wait=1800)["records"] == []
    clock.now = 1800.0
    taken = s.take(False, wait=1800)
    by_key = {r["context"]["episode"]: r for r in taken["records"]}
    assert set(by_key) == {"a", "b", "never", "gone"}
    assert by_key["a"]["reward"] == 1.0 and by_key["a"]["context"]["group_id"] == "g"
    assert by_key["never"]["reward"] is None and by_key["never"]["context"]["graded"] is False
    assert by_key["b"]["context"]["graded"] is False
    assert by_key["gone"]["lost"] is True and by_key["gone"]["context"]["no_record"] is True
    out = metrics_of(taken, 1)
    assert out["agent/rollout/episodes"] == 3 and out["agent/rollout/episodes_lost"] == 1
    assert out["agent/rollout/episodes_ungraded"] == 2
    assert out["agent/rollout/reward"] == 1.0  # an ungraded episode is not a failure
    assert out["agent/rollout/avg_turns"] == 4.0  # but it counts in what the agent side knows
    grade(s, "never", 0.0, "g")  # too late: dropped
    assert s.take(False, wait=1800)["records"] == [] and s.info() == {"groups": 0, "ended": 0, "pending": 0, "outcomes": 0, "discarded": 0}


def test_an_episode_after_its_group_was_ended_is_a_group_of_its_own_with_the_groups_name():
    s, clock = store()
    for key in ("a", "b"):
        s.add_pending(key, record(2, key=key))
        grade(s, key, 1.0, "g")
    s.add_pending("c", record(2, key="c"))
    grade(s, "c", 0.0, "g")  # a third episode of a group of two (a refill), before the group was taken
    taken = s.take(False, wait=1800)["records"]
    assert sorted(r["context"]["episode"] for r in taken) == ["a", "b", "c"]
    assert {r["context"]["group_id"] for r in taken} == {"g"}


def test_groups_known_at_the_end_of_the_episode_still_work_the_old_way():
    s, _ = store()
    s.add_episode("g", {"reward": 1.0, "lost": False, "context": {}})
    assert s.take(False)["records"] == []
    s.end_group("g", validation=False)
    taken = s.take(False)["records"]
    assert taken[0]["context"] == {"group_id": "g", "validation": False}
