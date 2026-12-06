"""Every episode's record on its way from the rollout workers to the trainer's metrics.

The agent records (:func:`agentfly.agents.rollout.loop.records.episode_record`); this module carries. verl's
trainer only ever sees the rows of groups it accepted, so the records of every episode, and what became of each
group, travel beside verl's queue through one small store (a Ray actor, found by name):

- a worker adds each finished episode's record (:func:`send_episode`), lost ones included, and says when a group
  has ended and whether the worker dropped it (:func:`send_group_end`);
- the trainer adds its own decisions about groups (:func:`send_group_events`: no variance, too stale, trained);
- at each training step, and at each validation, the trainer takes the records of the groups that have ended
  since it last asked (:func:`take`), writes them to disk and aggregates them (:mod:`.advantage`).

A group's records are handed over together, once its last episode has ended: a group split over two training
steps would otherwise be counted as two groups in the group mix. Validation and training are told apart by the
group's end, which the worker stamps: the agent does not know which it ran.

The store itself is shared by the hooks (:mod:`agentfly.hooks.records`); here are verl's ways in and out of it.

Nothing here may cost an episode or a training step: every call is best-effort and logs its failure.
"""

import logging
from typing import Any, Dict, Iterable, Optional

from ...agents.rollout.loop.records import DROPPED, TRAINED, episode_record, group_event
from ..records import MAX_GROUPS, STORE_NAME, RecordStore, store, write

logger = logging.getLogger(__name__)


def send_episode(trajectory, group_id: str, context: Optional[Dict[str, Any]] = None) -> None:
    """From a worker: the finished episode's record, under verl's group (the prompt's uid: the agent ran the
    episode alone, so the trajectory's own group is not the training group)."""
    try:
        actor = store(create=True)
        if actor is not None:
            actor.add_episode.remote(str(group_id), episode_record(trajectory, context))
    except Exception:  # noqa: BLE001
        logger.exception("could not send the record of episode %s", getattr(trajectory, "episode_id", None))


def send_group_end(group_id: str, validation: bool, reason: Optional[str] = None) -> None:
    """From a worker: the group's last episode has ended; ``reason`` when the worker dropped the group."""
    try:
        actor = store(create=True)
        if actor is not None:
            actor.end_group.remote(str(group_id), bool(validation), reason)
    except Exception:  # noqa: BLE001
        logger.exception("could not report the end of group %s", group_id)


def send_group_events(fate: str, groups_by_reason: Dict[Optional[str], Iterable[str]], **fields: Any) -> None:
    """From the trainer: what it decided about training groups, ``{reason: group ids}`` (reason None for trained)."""
    try:
        events = [group_event(str(g), fate, reason, by="trainer", **fields)
                  for reason, groups in groups_by_reason.items() for g in groups]
        actor = store() if events else None
        if actor is not None:
            actor.add_events.remote(events)
    except Exception:  # noqa: BLE001
        logger.exception("could not report group events")


def report_dropped(groups_by_reason: Dict[str, Iterable[str]], step: Optional[int] = None) -> None:
    """Called where verl's replay buffer evicts finished groups (``_evict_terminal_groups``)."""
    send_group_events(DROPPED, groups_by_reason, step=step)


def take(validation: bool, timeout: float = 60.0) -> Dict[str, Any]:
    """From the trainer: what :meth:`RecordStore.take` returns; empty when there is no store or it does not answer."""
    empty = {"records": [], "events": [], "discarded": 0}
    try:
        actor = store()
        if actor is None:
            return empty
        import ray

        return ray.get(actor.take.remote(bool(validation)), timeout=timeout)
    except Exception:  # noqa: BLE001
        logger.exception("could not take the episode records")
        return empty


__all__ = ["RecordStore", "TRAINED", "DROPPED", "send_episode", "send_group_end", "send_group_events",
           "report_dropped", "take", "write"]
