"""GRPO with an own-score term for named agents, for ``per_segment`` batches.

Every row gets the outcome term of GRPO, ``R - b``: its episode's outcome against the mean outcome of its
group's episodes (each episode once). Rows of the agents named in ``algorithm.estimator_kwargs.credit_agents``
(for example a planner subagent, whose plan a judge scores) get a second term, their session's own reward ``S``
(``session_reward``) against the group's mean of it::

    advantage = (R - b) + credit_lambda * (S - S_mean)

``S_mean`` is taken over the group's episodes, each counted once with the mean ``S`` of its credited sessions.
Both terms are plain differences (no division by the group's spread): a score from a judge differs between two
calls on the same input, and dividing a small spread would turn that into a full-size signal.

A credited session whose own reward is not a number (the judge failed) has no second term and is left out of
``S_mean``. A group with one episode gets no outcome term, and a group with fewer than two episodes that have
an own score gets no second term, as a lone episode has nothing to be compared with. With no credited agents,
or ``credit_lambda = 0``, this is :mod:`.grpo_episode` without the division by the std.

``algorithm.estimator_kwargs``: ``credit_agents`` (list of agent names, default none), ``credit_lambda``
(default 1.0). The structure follows :mod:`.grpo_tree`: an outcome term for every row, plus a specific
comparison added with a coefficient.
"""

from collections import defaultdict
from typing import Any, Dict, Iterable, Tuple

import numpy as np
import torch

from .common import batch_field, config_value, episode_outcomes
from .registry import register_estimator


def compute_grpo_credit_advantage(
    token_level_rewards: torch.Tensor,  # [B, L] the episode outcome on the row's reward token
    response_mask: torch.Tensor,  # [B, L] 1 on policy tokens
    uid: np.ndarray,  # [B] group (task) of each row
    episode: np.ndarray,  # [B] episode of each row (rows of one episode share it)
    agent_name: np.ndarray,  # [B] the agent that produced each row
    session_id: np.ndarray,  # [B]
    session_reward: np.ndarray,  # [B] the row's own session reward (not a number: none)
    credit_agents: Iterable[str] = (),
    credit_lambda: float = 1.0,
) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, float]]:
    """Advantages ``[B, L]`` (equal to the returns, as in verl's GRPO) and what the two terms were, for logging."""
    credited = set(credit_agents or ())
    outcome, group_episodes = episode_outcomes(token_level_rewards, uid, episode)
    # A discarded episode has no policy tokens: it has no outcome, so it stays out of its group's baseline.
    has_tokens = response_mask.bool().any(dim=-1)
    valid = {(uid[i], episode[i]) for i in range(len(uid)) if has_tokens[i]}
    baseline = {}
    for group, keys in group_episodes.items():
        keys = [key for key in keys if key in valid]
        if len(keys) > 1:
            baseline[group] = float(torch.stack([outcome[key] for key in keys]).float().mean())

    # each episode's own score: the mean over its credited sessions that have one (a session may span several rows)
    session_scores: Dict[Any, Dict[int, float]] = defaultdict(dict)
    for i in range(len(uid)):
        score = float(session_reward[i])
        if str(agent_name[i]) in credited and has_tokens[i] and np.isfinite(score):
            session_scores[(uid[i], episode[i])][int(session_id[i])] = score
    group_scores: Dict[Any, list] = defaultdict(list)
    for (group, _), scores in session_scores.items():
        group_scores[group].append(sum(scores.values()) / len(scores))
    score_mean = {group: sum(v) / len(v) for group, v in group_scores.items() if len(v) > 1}

    outcome_term = torch.zeros_like(token_level_rewards[:, 0])
    credit_term = torch.zeros_like(outcome_term)
    for i in range(len(uid)):
        if uid[i] in baseline and (uid[i], episode[i]) in valid:
            outcome_term[i] = float(outcome[(uid[i], episode[i])]) - baseline[uid[i]]
        score = float(session_reward[i])
        if str(agent_name[i]) in credited and np.isfinite(score) and uid[i] in score_mean:
            credit_term[i] = credit_lambda * (score - score_mean[uid[i]])
    advantages = (outcome_term + credit_term).unsqueeze(-1) * response_mask

    tokens = response_mask.sum(dim=-1).float()
    is_credited = torch.tensor([str(a) in credited for a in agent_name], dtype=torch.bool, device=tokens.device)
    total = float(tokens.sum()) or 1.0

    def mean_abs(term, rows):
        weight = float(tokens[rows].sum())
        return float((term[rows].abs() * tokens[rows]).sum()) / weight if weight else 0.0

    stats = {
        "credit/credited_token_share": float(tokens[is_credited].sum()) / total,
        "credit/outcome_term_abs": mean_abs(outcome_term, torch.ones_like(is_credited)),
        "credit/credit_term_abs": mean_abs(credit_term, is_credited),
        "credit/groups_with_outcome_term": float(sum(
            1 for g in baseline if len({float(outcome[k]) for k in group_episodes[g] if k in valid}) > 1)),
        "credit/groups_with_credit_term": float(len(score_mean)),
        "credit/sessions_without_score": float(len({
            (uid[i], episode[i], int(session_id[i])) for i in range(len(uid))
            if str(agent_name[i]) in credited and has_tokens[i] and not np.isfinite(float(session_reward[i]))})),
    }
    return advantages, advantages, stats


@register_estimator("grpo_credit", layout="per_segment")
def grpo_credit_per_segment(data: Any, config: Any) -> Tuple[torch.Tensor, torch.Tensor]:
    def field(name):
        return batch_field(data, name, "grpo_credit", "per_segment")

    kwargs = config_value(config, "estimator_kwargs", None) or {}
    advantages, returns, stats = compute_grpo_credit_advantage(
        token_level_rewards=field("token_level_rewards"),
        response_mask=field("action_mask"),
        uid=field("uid"),
        episode=field("batch_idx"),
        agent_name=field("agent_name"),
        session_id=field("session_id"),
        session_reward=field("session_reward"),
        credit_agents=list(kwargs.get("credit_agents") or ()),
        credit_lambda=float(kwargs.get("credit_lambda", 1.0)),
    )
    data.meta_info["estimator_metrics"] = stats  # the trainer hook logs these (agentfly.hooks.verl.advantage)
    return advantages, returns
