"""grpo_credit: the outcome term of GRPO for every row, plus an own-score term for the rows of named agents."""

import numpy as np
import torch

from agentfly.algorithms import get_estimator
from agentfly.algorithms.grpo_credit import compute_grpo_credit_advantage
from agentfly.algorithms.grpo_episode import compute_grpo_episode_advantage

NAN = float("nan")


def batch(rows, length=3):
    """rows: (group, episode, agent, session, outcome, own score)."""
    rewards = torch.zeros(len(rows), length)
    rewards[:, -1] = torch.tensor([r[4] for r in rows], dtype=torch.float32)
    return dict(
        token_level_rewards=rewards, response_mask=torch.ones(len(rows), length),
        uid=np.array([r[0] for r in rows], dtype=object), episode=np.array([r[1] for r in rows]),
        agent_name=np.array([r[2] for r in rows], dtype=object), session_id=np.array([r[3] for r in rows]),
        session_reward=np.array([r[5] for r in rows], dtype=np.float32))


def per_row(advantages):
    return [round(float(a), 4) for a in advantages[:, 0]]


def test_without_credited_agents_it_is_grpo_episode_without_the_std():
    b = batch([("G", 0, "main", 0, 1.0, 1.0), ("G", 0, "planner", 1, 1.0, 0.9), ("G", 1, "main", 0, 0.0, 0.0), ("G", 2, "main", 0, 0.0, 0.0)])
    adv, returns, _ = compute_grpo_credit_advantage(**b)
    expected, _ = compute_grpo_episode_advantage(b["token_level_rewards"], b["response_mask"], b["uid"], b["episode"],
                                                 norm_adv_by_std_in_grpo=False)
    torch.testing.assert_close(adv, expected)
    torch.testing.assert_close(adv, returns)
    zero, _, _ = compute_grpo_credit_advantage(**b, credit_agents=["planner"], credit_lambda=0.0)
    torch.testing.assert_close(zero, expected)


def test_all_fail_group_trains_the_planner_on_its_plan_score_alone():
    b = batch([("G", 0, "main", 0, 0.0, 0.0), ("G", 0, "planner", 1, 0.0, 0.9), ("G", 0, "engineer", 2, 0.0, 0.0),
               ("G", 1, "main", 0, 0.0, 0.0), ("G", 1, "planner", 1, 0.0, 0.6),
               ("G", 2, "main", 0, 0.0, 0.0), ("G", 2, "planner", 1, 0.0, 0.3)])
    adv, _, stats = compute_grpo_credit_advantage(**b, credit_agents=["planner"])
    assert per_row(adv) == [0.0, 0.3, 0.0, 0.0, 0.0, 0.0, -0.3]  # plan score against the group's mean, 0.6
    assert stats["credit/groups_with_outcome_term"] == 0 and stats["credit/groups_with_credit_term"] == 1


def test_mixed_group_adds_the_two_terms_with_the_coefficient():
    b = batch([("G", 0, "main", 0, 1.0, 1.0), ("G", 0, "planner", 1, 1.0, 0.5), ("G", 1, "main", 0, 0.0, 0.0), ("G", 1, "planner", 1, 0.0, 0.9)])
    adv, _, _ = compute_grpo_credit_advantage(**b, credit_agents=["planner"], credit_lambda=0.5)
    # outcome term +-0.5; plan term 0.5 * (score - 0.7)
    assert per_row(adv) == [0.5, 0.4, -0.5, -0.4]


def test_two_planners_in_an_episode_count_once_in_the_group_mean():
    b = batch([("G", 0, "planner", 1, 0.0, 0.0), ("G", 0, "planner", 2, 0.0, 0.8), ("G", 1, "planner", 1, 0.0, 0.6)])
    adv, _, _ = compute_grpo_credit_advantage(**b, credit_agents=["planner"])
    assert per_row(adv) == [-0.5, 0.3, 0.1]  # episode values 0.4 and 0.6, mean 0.5


def test_a_session_the_judge_failed_on_has_no_plan_term_and_is_left_out_of_the_mean():
    b = batch([("G", 0, "planner", 1, 0.0, NAN), ("G", 1, "planner", 1, 0.0, 0.9), ("G", 2, "planner", 1, 0.0, 0.5)])
    adv, _, stats = compute_grpo_credit_advantage(**b, credit_agents=["planner"])
    assert per_row(adv) == [0.0, 0.2, -0.2] and stats["credit/sessions_without_score"] == 1
    assert not torch.isnan(adv).any()


def test_one_scored_plan_in_a_group_has_nothing_to_be_compared_with():
    b = batch([("G", 0, "planner", 1, 0.0, 0.9), ("G", 1, "main", 0, 0.0, 0.0), ("H", 0, "planner", 1, 1.0, 0.9)])
    adv, _, _ = compute_grpo_credit_advantage(**b, credit_agents=["planner"])
    assert per_row(adv) == [0.0, 0.0, 0.0]  # H has one episode: no outcome term either


def test_groups_do_not_mix_and_masked_tokens_get_nothing():
    b = batch([("G", 0, "planner", 1, 0.0, 0.9), ("G", 1, "planner", 1, 0.0, 0.5), ("H", 0, "planner", 1, 0.0, 0.2), ("H", 1, "planner", 1, 0.0, 0.4)])
    b["response_mask"][0, 0] = 0
    adv, _, _ = compute_grpo_credit_advantage(**b, credit_agents=["planner"])
    assert per_row(adv[:, 1:]) == [0.2, -0.2, -0.1, 0.1] and float(adv[0, 0]) == 0.0


def test_registered():
    assert callable(get_estimator("grpo_credit", "per_segment"))
