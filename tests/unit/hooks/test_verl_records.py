"""The hook's record store and the trainer-side publishing, without Ray or a trainer."""

import json
from types import SimpleNamespace

import pytest

from agentfly.agents.rollout.loop.records import DROPPED, TRAINED, episode_record, group_event
from agentfly.agents.types import Segment, Trajectory
from agentfly.hooks.verl import advantage, records


def record(reward, turns=4, lost=False):
    t = Trajectory(segments=[Segment(messages=[])], reward=reward, num_turns=turns, tool_call_counts={"bash": turns},
                   group_id="its-own", metrics={"acc": reward, **({"discard_episode": 1.0} if lost else {})})
    return episode_record(t, {"session": 0})


def test_a_group_is_handed_over_whole_and_only_after_it_ended():
    s = records.RecordStore()
    s.add_episode("g1", record(1.0))
    s.add_episode("g2", record(0.0))
    assert s.take(False)["records"] == []  # no group has ended
    s.add_episode("g1", record(0.0))
    s.end_group("g1", validation=False)
    taken = s.take(False)
    assert [r["reward"] for r in taken["records"]] == [1.0, 0.0]
    assert {r["context"]["group_id"] for r in taken["records"]} == {"g1"}  # verl's group, not the agent's own
    assert all(r["context"]["validation"] is False for r in taken["records"])
    assert s.take(False)["records"] == []  # each episode once
    s.end_group("g2", validation=False)
    assert len(s.take(False)["records"]) == 1


def test_validation_and_training_are_kept_apart():
    s = records.RecordStore()
    for group, validation in (("t", False), ("v", True)):
        s.add_episode(group, record(1.0))
        s.end_group(group, validation=validation)
    s.add_events([group_event("t", DROPPED, "no_variance", by="trainer")])
    val = s.take(True)
    assert [r["context"]["group_id"] for r in val["records"]] == ["v"] and val["events"] == []
    train = s.take(False)
    assert [r["context"]["group_id"] for r in train["records"]] == ["t"]
    assert [e["reason"] for e in train["events"]] == ["no_variance"]


def test_worker_and_trainer_decisions_both_arrive_as_events():
    s = records.RecordStore()
    s.add_episode("bad", record(0.0, lost=True))
    s.end_group("bad", validation=False, reason="unhealthy")
    s.add_events([group_event("flat", DROPPED, "no_variance", by="trainer"), group_event("ok", TRAINED, by="trainer")])
    events = s.take(False)["events"]
    assert [(e["group_id"], e["fate"], e["reason"], e["by"]) for e in events] == [
        ("bad", DROPPED, "unhealthy", "worker"), ("flat", DROPPED, "no_variance", "trainer"), ("ok", TRAINED, None, "trainer")]
    assert s.take(False)["events"] == []


def test_the_store_does_not_grow_when_nobody_takes():
    s = records.RecordStore(max_groups=3)
    for i in range(5):
        s.add_episode(f"g{i}", record(1.0))
        s.end_group(f"g{i}", validation=False)
    taken = s.take(False)
    assert [r["context"]["group_id"] for r in taken["records"]] == ["g2", "g3", "g4"] and taken["discarded"] == 2


@pytest.fixture
def local_store(monkeypatch):
    """The module's functions against a store in this process, in place of the Ray actor."""
    s = records.RecordStore()
    monkeypatch.setattr(records, "send_group_events", lambda fate, by_reason, **f: s.add_events(
        [group_event(str(g), fate, reason, by="trainer", **f) for reason, groups in by_reason.items() for g in groups]))
    monkeypatch.setattr(records, "take", lambda validation, timeout=60.0: s.take(validation))
    return s


def config(directory):
    return SimpleNamespace(agent=SimpleNamespace(run_config={"save_records_dir": str(directory)}), trainer=SimpleNamespace(default_local_dir="unused"))


def test_all_episode_metrics_next_to_the_trained_ones(local_store, tmp_path):
    """One mixed group is trained, two flat groups are dropped by the trainer, one lost an episode and was
    dropped by its worker: ``agent/rollout/*`` covers all of them, the batch only the first."""
    groups = {"mixed": [1.0, 0.0], "failed": [0.0, 0.0], "solved": [1.0, 1.0]}
    for group, rewards in groups.items():
        for reward in rewards:
            local_store.add_episode(group, record(reward))
        local_store.end_group(group, validation=False)
    local_store.add_episode("unhealthy", record(0.0, turns=40, lost=True))
    local_store.add_episode("unhealthy", record(1.0, turns=8))
    local_store.end_group("unhealthy", validation=False, reason="unhealthy")
    records.report_dropped({"stale": set(), "no_variance": {"failed", "solved"}}, step=7)

    out = advantage.rollout_metrics(config(tmp_path), 7, batch_keys=["mixed_0_0", "mixed_0_1", "mixed_1_0"])

    assert out["agent/rollout/reward"] == pytest.approx(4 / 7)  # 7 finished episodes, 4 solved; the lost one is not one
    assert out["agent/rollout/episodes"] == 7 and out["agent/rollout/episodes_lost"] == 1
    assert out["agent/rollout/avg_turns"] == pytest.approx((6 * 4 + 8) / 7)
    assert out["agent/rollout/groups_trained"] == 1
    assert out["agent/rollout/groups_dropped/no_variance"] == 2 and out["agent/rollout/groups_dropped/unhealthy"] == 1
    # by verl's groups, not the agent's own (every record here carries the same one): mixed, failed, solved, and
    # the unhealthy group's one finished episode
    assert out["agent/rollout/group/num_groups"] == 4 and out["agent/rollout/group/frac_mixed"] == 0.25
    assert out["agent/rollout/group/frac_all_fail"] == 0.25 and out["agent/rollout/group/frac_all_pass"] == 0.5
    written = [json.loads(line) for line in (tmp_path / "step_7.jsonl").read_text().splitlines()]
    assert len(written) == 8 and sum(r["lost"] for r in written) == 1
    events = [json.loads(line) for line in (tmp_path / "groups_step_7.jsonl").read_text().splitlines()]
    assert sorted((e["group_id"], e["reason"]) for e in events if e["fate"] == DROPPED) == [
        ("failed", "no_variance"), ("solved", "no_variance"), ("unhealthy", "unhealthy")]
    assert advantage.rollout_metrics(config(tmp_path), 8, batch_keys=[]) == {}  # nothing new: nothing reported


def test_validation_is_published_under_its_own_prefix_and_file(local_store, tmp_path):
    local_store.add_episode("v1", record(1.0, turns=6))
    local_store.end_group("v1", validation=True)
    local_store.add_episode("t1", record(0.0))
    local_store.end_group("t1", validation=False)
    out = advantage.rollout_metrics(config(tmp_path), 10, validation=True)
    assert out["val/agent/rollout/reward"] == 1.0 and out["val/agent/rollout/avg_turns"] == 6
    assert all(name.startswith("val/agent/rollout/") for name in out)
    assert (tmp_path / "val_step_10.jsonl").exists() and not (tmp_path / "step_10.jsonl").exists()


def test_without_a_store_nothing_is_reported_and_nothing_fails(tmp_path):
    assert advantage.rollout_metrics(config(tmp_path), 3, batch_keys=["g_0_0"]) == {}
    records.send_group_end("g", False)  # no Ray here: a no-op
    assert list(tmp_path.iterdir()) == []
