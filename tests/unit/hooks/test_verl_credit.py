"""Which rows of a finished group are stored (agentfly.hooks.verl.credit), and the per-row fields the estimators get."""

import math
from types import SimpleNamespace

import numpy as np

from agentfly.hooks.verl.advantage import attach_row_fields
from agentfly.hooks.verl.credit import select_rows

NAN = float("nan")


def row(agent, session, outcome, own=None):
    meta = {"agent_name": agent, "session_id": session, "session_reward": outcome if own is None else own}
    return SimpleNamespace(reward_score=outcome, extra_fields={"agentfly": meta})


def episode(outcome, plan, extra_planner=None):
    rows = [row("planner", 1, outcome, plan), row("engineer", 2, outcome), row("engineer", 3, outcome)]
    if extra_planner is not None:
        rows.append(row("planner", 4, outcome, extra_planner))
    return rows + [row("main", 0, outcome)]  # the main agent's row is last, as the hook orders them


def agents(kept):
    return [[r.extra_fields["agentfly"]["agent_name"] for r in rows] for rows in kept]


def test_outcomes_differ_every_row_is_kept():
    group = [episode(1.0, 0.9), episode(0.0, 0.5)]
    assert select_rows(group, ["planner"]) == group


def test_equal_outcomes_and_different_scores_keep_the_credited_rows_only():
    kept = select_rows([episode(0.0, 0.9), episode(0.0, 0.5), episode(0.0, 0.7, extra_planner=0.2)], ["planner"])
    assert agents(kept) == [["planner"], ["planner"], ["planner", "planner"]]


def test_no_credited_agents_keeps_every_row():
    group = [episode(0.0, 0.9), episode(0.0, 0.5)]
    assert select_rows(group, []) == group


def test_a_group_without_any_difference_is_dropped():
    assert select_rows([episode(0.0, 0.81), episode(0.0, 0.80)], ["planner"]) is None  # nearer than the score step
    assert select_rows([episode(0.0, 0.9), [row("main", 0, 0.0)]], ["planner"]) is None  # one scored plan
    assert select_rows([episode(1.0, 0.7), episode(1.0, 0.7)], ["planner"]) is None  # all solved alike, plans alike
    assert select_rows([[row("main", 0, 0.0)], [row("main", 0, 0.0)]], ["planner"]) is None  # no plans at all


def test_a_row_without_a_score_is_not_kept_and_a_lost_episode_stays_empty():
    kept = select_rows([episode(0.0, 0.9), episode(0.0, 0.3), episode(0.0, NAN), []], ["planner"])
    assert agents(kept) == [["planner"], ["planner"], [], []]


def test_row_fields_for_the_estimators():
    data = SimpleNamespace(non_tensor_batch={})
    attach_row_fields(data, [{"agentfly": {"agent_name": "planner", "session_id": 3, "session_depth": 1, "session_reward": 0.7}},
                             {"agentfly": {"agent_name": "main", "session_id": 0, "session_reward": NAN}}, {}, None])
    fields = data.non_tensor_batch
    assert list(fields["agent_name"]) == ["planner", "main", "", ""] and list(fields["session_id"]) == [3, 0, 0, 0]
    assert abs(float(fields["session_reward"][0]) - 0.7) < 1e-6 and all(math.isnan(float(x)) for x in fields["session_reward"][1:])
    assert fields["session_reward"].dtype == np.float32 and len(fields["session_depth"]) == 4
