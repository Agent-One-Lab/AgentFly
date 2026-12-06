"""Episode records and their aggregation: plain data in, named values out."""

import json

import pytest

from agentfly.agents.rollout.loop import metrics, records
from agentfly.agents.types import Segment, Trajectory


def trajectory(reward, group, *, turns=3, tools=None, time=10.0, extra=None, sessions=None, segments=1):
    return Trajectory(
        segments=[Segment(messages=[{"role": "assistant", "content": "x" * 50}]) for _ in range(segments)],
        reward=reward, group_id=group, num_turns=turns, tool_call_counts=tools if tools is not None else {"bash": 2},
        rollout_time_sec=time, metrics=dict(extra or {}), sessions=sessions or [], finish_reason="terminal",
    )


def test_record_keeps_the_fields_and_drops_the_conversations():
    t = trajectory(1.0, "g1", extra={"acc": 1.0, "note": "text"}, segments=2)
    record = records.episode_record(t, context={"validation": False, "step": 4})
    assert "segments" not in record and record["num_segments"] == 2
    assert record["reward"] == 1.0 and record["group_id"] == "g1" and record["num_turns"] == 3
    assert record["metrics"] == {"acc": 1.0, "note": "text"}
    assert record["lost"] is False and record["context"] == {"validation": False, "step": 4}
    assert "x" * 50 not in json.dumps(record)  # JSON-ready, and no conversation text in it


def test_lost_comes_from_the_reward_marking_the_episode_discarded():
    assert records.episode_record(trajectory(0.0, "g", extra={"discard_episode": 1.0}))["lost"] is True
    assert records.episode_record(trajectory(0.0, "g", extra={"discard_episode": 0.0}))["lost"] is False
    assert records.episode_record(trajectory(0.0, "g"))["lost"] is False


BATCH_SESSIONS = [{"session_id": 0, "agent": "main", "turns": 2, "tool_call_counts": {"delegate": 2}},
                  {"session_id": 1, "agent": "engineer", "turns": 40, "tool_call_counts": {"bash": 38}},
                  {"session_id": 2, "agent": "engineer", "turns": 12, "tool_call_counts": {"bash": 10, "edit": 2}}]


def batch():
    return [
        trajectory(1.0, "a", turns=5, tools={"bash": 4, "submit": 1}, time=30.0, extra={"acc": 1.0, "changed_files": 2}, sessions=BATCH_SESSIONS),
        trajectory(0.0, "a", turns=9, tools={"bash": 9}, time=50.0, extra={"acc": 0.0, "changed_files": 0}),
        trajectory(1.0, "b", turns=2, tools={}, time=0.0, extra={"acc": 1.0, "changed_files": 1}, segments=3),
        trajectory(1.0, "b", turns=4, tools={"bash": 1}, time=20.0, extra={"acc": 1.0, "changed_files": 1}),
    ]


def test_summary_of_a_batch_with_subagents_tools_and_two_groups():
    """Every value by hand. Apart from the two episode counts, these are the names and numbers
    ``RolloutMetrics.record_step`` reported before the aggregation was separated from it (compared on this batch
    when it was, 2026-12-01)."""
    scalars, histograms = records.summarize([records.episode_record(t) for t in batch()])
    assert scalars == pytest.approx({
        "agent/rollout/episodes": 4, "agent/rollout/episodes_lost": 0,
        "agent/rollout/time/min": 0.0, "agent/rollout/time/max": 50.0, "agent/rollout/time/avg": 25.0,
        "agent/rollout/avg_segments": 1.5,  # 1, 1, 3, 1
        "agent/rollout/avg_turns": 5.0,  # 5, 9, 2, 4
        "agent/rollout/avg_tool_calls": 3.75, "agent/rollout/tool_calls/bash": 3.5, "agent/rollout/tool_calls/submit": 0.25,
        "agent/rollout/avg_subagents": 0.5,  # two engineers in four episodes
        "agent/rollout/engineer/avg_turns": 26.0, "agent/rollout/engineer/avg_tool_calls": 25.0,
        "agent/rollout/engineer/tool_calls/bash": 24.0, "agent/rollout/engineer/tool_calls/edit": 1.0,
        "agent/rollout/reward": 0.75, "agent/rollout/acc": 0.75, "agent/rollout/changed_files": 1.0,
        "agent/rollout/group/num_groups": 2, "agent/rollout/group/samples_per_task": 2.0,
        "agent/rollout/group/pass_rate_mean": 0.75, "agent/rollout/group/frac_all_fail": 0.0,
        "agent/rollout/group/frac_all_pass": 0.5, "agent/rollout/group/frac_mixed": 0.5,
        "agent/rollout/group/frac_zero_advantage": 0.5, "agent/rollout/group/reward_std_mean": 0.25,
    })
    assert histograms == {"agent/rollout/group/pass_rate_hist": [0.5, 1.0]}


def test_rollout_metrics_publishes_the_summary_and_nothing_else_as_numbers(monkeypatch):
    """The publisher adds no value of its own beyond the axis: what it sends is what the aggregation returns."""
    events = []
    monkeypatch.setattr(metrics, "emit", events.append)
    metrics.RolloutMetrics().record_step(global_step=3, trajectories=batch())
    scalars, histograms = records.summarize([records.episode_record(t) for t in batch()])
    assert {e.name: e.value for e in events if e.kind == "scalar"} == {**scalars, "agent/rollout/step": 3}
    assert {e.name: e.value for e in events if e.kind == "hist"} == histograms
    assert all(e.x == 3 and e.x_name == "agent/rollout/step" for e in events)


def test_lost_episodes_are_counted_and_left_out_of_the_means():
    batch = [records.episode_record(t) for t in (
        trajectory(1.0, "a", turns=4), trajectory(0.0, "a", turns=8),
        trajectory(0.0, "a", turns=100, extra={"discard_episode": 1.0}),
    )]
    scalars, _ = records.summarize(batch)
    assert scalars["agent/rollout/episodes"] == 2 and scalars["agent/rollout/episodes_lost"] == 1
    assert scalars["agent/rollout/reward"] == 0.5 and scalars["agent/rollout/avg_turns"] == 6
    assert scalars["agent/rollout/group/frac_mixed"] == 1.0


def test_all_episodes_and_trained_episodes_are_two_sets_of_the_same_records():
    """Dropped groups count in the first and not in the second; the aggregation is the same function."""
    mixed = [trajectory(1.0, "mixed"), trajectory(0.0, "mixed")]
    failed = [trajectory(0.0, "failed"), trajectory(0.0, "failed")]
    solved = [trajectory(1.0, "solved"), trajectory(1.0, "solved")]
    everything = [records.episode_record(t) for t in mixed + failed + failed + solved]
    events = [records.group_event("mixed", records.TRAINED, step=7),
              records.group_event("failed", records.DROPPED, "no_variance"),
              records.group_event("failed2", records.DROPPED, "no_variance"),
              records.group_event("solved", records.DROPPED, "no_variance"),
              records.group_event("gone", records.DROPPED, "unhealthy")]
    trained_groups = {e["group_id"] for e in events if e["fate"] == records.TRAINED}

    all_scalars, _ = records.summarize(everything, events)
    trained_scalars, _ = records.summarize([r for r in everything if r["group_id"] in trained_groups])

    assert all_scalars["agent/rollout/reward"] == pytest.approx(3 / 8) and trained_scalars["agent/rollout/reward"] == 0.5
    assert all_scalars["agent/rollout/episodes"] == 8 and trained_scalars["agent/rollout/episodes"] == 2
    assert all_scalars["agent/rollout/groups_trained"] == 1
    assert all_scalars["agent/rollout/groups_dropped/no_variance"] == 3
    assert all_scalars["agent/rollout/groups_dropped/unhealthy"] == 1


def test_missing_fields_are_left_out_and_text_or_boolean_values_are_not_averaged():
    a = records.episode_record(trajectory(None, None, turns=None, tools=None, time=None, extra={"flag": True, "output": "text", "f1": 0.5}))
    a["tool_call_counts"] = None
    b = records.episode_record(trajectory(None, None, turns=0, tools={}, time=None, extra={"f1": 1.0}))
    scalars, histograms = records.summarize([a, b])
    assert scalars == {"agent/rollout/episodes": 2.0, "agent/rollout/episodes_lost": 0.0, "agent/rollout/avg_segments": 1.0,
                       "agent/rollout/avg_turns": 0.0, "agent/rollout/avg_tool_calls": 0.0, "agent/rollout/f1": 0.75}
    assert histograms == {}


def test_nothing_is_reported_for_an_empty_set():
    assert records.summarize([]) == ({}, {})
    assert records.summarize([], [records.group_event("g", records.DROPPED, "stale")]) == ({"agent/rollout/groups_dropped/stale": 1.0}, {})


def test_the_callers_group_takes_the_place_of_the_agents_own():
    """A trainer's hook runs each episode alone, so the agent gives each a group of its own; the hook's group
    (``context["group_id"]``) is the one the group mix is about."""
    batch = [records.episode_record(trajectory(reward, f"own-{i}"), {"group_id": "task"}) for i, reward in enumerate((1.0, 0.0))]
    scalars, _ = records.summarize(batch)
    assert scalars["agent/rollout/group/num_groups"] == 1 and scalars["agent/rollout/group/frac_mixed"] == 1.0
    alone, _ = records.summarize([records.episode_record(trajectory(reward, f"own-{i}")) for i, reward in enumerate((1.0, 0.0))])
    assert "agent/rollout/group/frac_mixed" not in alone  # two groups of one episode: no mix to report
