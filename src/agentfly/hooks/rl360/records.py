"""RL360's ways in and out of the record store (:mod:`agentfly.hooks.records`).

Under RL360 the service finishes an episode before the harness grades it, so the service adds the episode's record
under the episode's key and the harness, which knows the grade and the training group, adds the outcome
(:func:`send_outcome`). At each training batch the trainer takes the records of the groups that are complete and
puts their values into its own metrics (:func:`rollout_metrics`), next to everything else it logs for that step.

The harness's process may run another Python environment than AgentFly's actors, so nothing of the agent is
imported here: the store writes and aggregates in its own process and returns plain numbers.
"""

import logging
from typing import Any, Dict, Optional

from ..records import DEFAULT_WAIT, store

logger = logging.getLogger(__name__)

NAMESPACE = "agentfly"  # where the episode actors create the store (agentfly.serve.actors.NAMESPACE)


def send_outcome(key: str, *, reward: Optional[float] = None, lost: bool = False, group_id: Optional[str] = None,
                 group_size: Optional[int] = None, **context: Any) -> None:
    """From the harness, once episode ``key`` is graded or known to be lost: ``reward`` (None when lost),
    ``group_id`` and ``group_size`` (the training group and how many episodes it has), and anything else worth
    keeping in the record's context (the task, the exit status, why it was lost). Not awaited."""
    try:
        actor = store(namespace=NAMESPACE)  # never created here: without an episode there is nothing to join
        if actor is not None:
            actor.add_outcome.remote(str(key), {
                "reward": None if reward is None else float(reward), "lost": bool(lost),
                "group_id": None if group_id is None else str(group_id),
                "group_size": None if not group_size else int(group_size), **context})
    except Exception:  # noqa: BLE001 -- best-effort
        logger.exception("could not send the outcome of episode %s", key)


def rollout_metrics(step: int, directory: Optional[str] = None, wait: float = DEFAULT_WAIT, timeout: float = 20.0) -> Dict[str, float]:
    """From the trainer, at a training batch: ``agent/rollout/...`` over every episode whose group became complete
    since the last call (all its episodes have an outcome, or ``wait`` seconds have passed since its first), the
    groups the trainer did not train on included. The records are written to ``directory`` as ``step_<N>.jsonl``.
    Empty when there is no store yet, or it does not answer within ``timeout`` seconds."""
    try:
        actor = store(namespace=NAMESPACE)
        if actor is None:
            return {}
        import ray

        return dict(ray.get(actor.take_metrics.remote(int(step), directory, float(wait)), timeout=timeout))
    except Exception:  # noqa: BLE001
        logger.exception("could not take the episode records")
        return {}
