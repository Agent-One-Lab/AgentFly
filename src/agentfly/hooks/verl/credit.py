"""Which rows of a finished group go to training, when some agents have a score of their own.

With the ``grpo_credit`` estimator (:mod:`agentfly.algorithms.grpo_credit`) a row's advantage is the outcome term,
plus an own-score term on the rows of the credited agents (``algorithm.estimator_kwargs.credit_agents``). In a
group whose episodes all had the same outcome the outcome term is 0 everywhere, so only the credited agents' rows
can carry a gradient; the others would cost a forward and backward pass each for nothing. They are left out here.
"""

import math
from typing import Iterable, List, Optional

SCORE_STEP = 0.05  # own scores closer than this are not a difference (a judge's spread on one input is about 0.03)


def own_score(output, credited) -> Optional[float]:
    """The row's own session reward when it is a credited agent's row and has one, else None."""
    meta = (output.extra_fields or {}).get("agentfly") or {}
    if str(meta.get("agent_name")) not in credited:
        return None
    try:
        score = float(meta.get("session_reward"))
    except (TypeError, ValueError):
        return None
    return score if math.isfinite(score) else None


def select_rows(episodes: List[list], credit_agents: Iterable[str]) -> Optional[List[list]]:
    """``episodes``: the rows of each episode of one group (an empty list for an episode without rows).
    Returns the rows to store, per episode, or ``None`` for a group that carries no training signal:

    - no agent is credited: every row (the selection is off);
    - the outcomes differ: every row;
    - the outcomes are equal and the credited agents' scores differ: the credited agents' scored rows only;
    - neither differs: ``None``. Every advantage would be 0, so the group is dropped and another task takes
      its place.
    """
    credited = set(credit_agents or ())
    if not credited:
        return episodes
    outcomes = {float(rows[-1].reward_score or 0.0) for rows in episodes if rows}
    if len(outcomes) > 1:
        return episodes
    values = []
    for rows in episodes:
        sessions = {}
        for row in rows:
            score = own_score(row, credited)
            if score is not None:
                sessions[(row.extra_fields["agentfly"].get("session_id"))] = score
        if sessions:
            values.append(round(sum(sessions.values()) / len(sessions) / SCORE_STEP))
    if len(values) < 2 or len(set(values)) < 2:
        return None
    return [[row for row in rows if own_score(row, credited) is not None] for rows in episodes]
