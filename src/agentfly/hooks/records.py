"""The record store shared by the hooks: every episode's record on its way from where it ran to the trainer's metrics.

The agent records (:func:`agentfly.agents.rollout.loop.records.episode_record`); a trainer only ever sees the rows
of the groups it accepted. So the records of every episode travel beside the trainer's own queue through one small
store (a Ray actor, found by name), and the trainer takes them at each training step:

- **the group is known when the episode ends** (verl: the worker runs the group): the worker adds each record
  under its group and says when the group has ended (:meth:`RecordStore.add_episode`, :meth:`RecordStore.end_group`);
- **the episode is graded elsewhere, afterwards** (RL360: its harness grades after the service finished the
  episode): the service adds the record under the episode's key (:meth:`RecordStore.add_pending`), the grader sends
  the outcome with the group (:meth:`RecordStore.add_outcome`), and the store joins the two. A group has ended when
  as many of its episodes have arrived as the grader said it has, or ``wait`` seconds after its first one.

A group's records are handed over together (:meth:`RecordStore.take`): a group split over two training steps would
otherwise be counted as two groups in the group mix.

Nothing here may cost an episode or a training step: every call is best-effort and logs its failure. This module
imports nothing of the agent at load time, so a process that only talks to the store can import it anywhere.
"""

import json
import logging
import os
import time
from collections import OrderedDict
from typing import Any, Dict, List, Optional

logger = logging.getLogger(__name__)

STORE_NAME = "agentfly_records"
MAX_GROUPS = 20000  # groups held for a trainer that never asks (a run on other trainer code); the oldest go first
DEFAULT_WAIT = 1800.0  # seconds: a record for its outcome, an outcome for its record, a group for its last episode


class RecordStore:
    """Episode records by group, the groups that have ended, and the group events waiting for the trainer."""

    def __init__(self, max_groups: int = MAX_GROUPS, clock=time.monotonic):
        self.max_groups = max_groups
        self.clock = clock
        self.episodes: "OrderedDict[str, List[Dict[str, Any]]]" = OrderedDict()  # group -> records, open groups too
        self.ended: "OrderedDict[str, Dict[str, Any]]" = OrderedDict()  # group -> {"validation", "event" or None}
        self.events: List[Dict[str, Any]] = []  # the trainer's decisions, all about training groups
        self.discarded = 0  # groups dropped from the store itself because nobody took them
        # Episodes graded elsewhere: the two halves waiting for each other, and the open groups' sizes and ages.
        self.pending: "OrderedDict[str, Dict[str, Any]]" = OrderedDict()  # episode key -> {"record", "at"}
        self.outcomes: "OrderedDict[str, Dict[str, Any]]" = OrderedDict()  # episode key -> {"outcome", "at"}
        self.joined: "OrderedDict[str, None]" = OrderedDict()  # keys already handed over (a later half is dropped)
        self.open_groups: Dict[str, Dict[str, Any]] = {}  # group -> {"size" or None, "at": its first episode's time}

    def add_episode(self, group_id: str, record: Dict[str, Any]) -> None:
        self.episodes.setdefault(group_id, []).append(record)
        while len(self.episodes) > self.max_groups:
            oldest, _ = self.episodes.popitem(last=False)
            self.ended.pop(oldest, None)
            self.open_groups.pop(oldest, None)
            self.discarded += 1

    def end_group(self, group_id: str, validation: bool, reason: Optional[str] = None) -> None:
        """The group's last episode has ended. ``reason``: why the worker dropped it, None when it did not."""
        from ..agents.rollout.loop.records import DROPPED, group_event

        event = group_event(group_id, DROPPED, reason, by="worker") if reason else None
        self.ended[group_id] = {"validation": bool(validation), "event": event}

    def add_events(self, events: List[Dict[str, Any]]) -> None:
        self.events.extend(events)
        del self.events[: max(0, len(self.events) - 10 * self.max_groups)]

    # --- episodes graded elsewhere

    def add_pending(self, key: str, record: Dict[str, Any]) -> None:
        """A finished episode's record, before anyone has graded it; ``key`` is what its outcome will carry."""
        if key in self.joined:
            return
        self.pending[key] = {"record": record, "at": self.clock()}
        self._join(key)
        self._trim(self.pending)

    def add_outcome(self, key: str, outcome: Dict[str, Any]) -> None:
        """How episode ``key`` ended for its grader: ``{"reward", "lost", "group_id", "group_size", ...}``, every
        field optional. ``reward`` and ``lost`` become the record's own fields; the rest goes into its context."""
        if key in self.joined:
            return
        self.outcomes[key] = {"outcome": dict(outcome), "at": self.clock()}
        self._join(key)
        self._trim(self.outcomes)

    def _trim(self, held: "OrderedDict[str, Any]") -> None:
        while len(held) > 8 * self.max_groups:
            held.popitem(last=False)

    def _join(self, key: str) -> None:
        if key in self.pending and key in self.outcomes:
            self._hand_over(key, self.pending.pop(key)["record"], self.outcomes.pop(key)["outcome"])

    def _hand_over(self, key: str, record: Dict[str, Any], outcome: Optional[Dict[str, Any]]) -> None:
        """Put the episode under its group, with what its grader said (``outcome`` None: it never said anything)."""
        context = record.setdefault("context", {})
        context["graded"] = outcome is not None
        group, size = f"__ungraded_{key}", 1
        if outcome is None:
            record["reward"] = None  # no outcome, which is not a failure
        else:
            if outcome.get("reward") is not None:
                record["reward"] = float(outcome["reward"])
            if outcome.get("lost"):
                record["lost"] = True
            context.update({k: v for k, v in outcome.items() if k not in ("reward", "lost", "group_size")})
            if outcome.get("group_id") is not None:
                group, size = str(outcome["group_id"]), outcome.get("group_size")
            else:
                group = f"__ungrouped_{key}"
        self.joined[key] = None
        self._trim(self.joined)
        if group in self.ended:  # its group was handed over already (it came after the wait): a group of its own
            group, size = f"{group}__late_{key}", 1
        self.add_episode(group, record)
        state = self.open_groups.setdefault(group, {"size": None, "at": self.clock()})
        state["size"] = int(size) if size else state["size"]
        if state["size"] and len(self.episodes.get(group, ())) >= state["size"]:
            self._close(group)

    def _close(self, group: str) -> None:
        self.open_groups.pop(group, None)
        if group in self.episodes:
            self.end_group(group, False)

    def expire(self, wait: float = DEFAULT_WAIT) -> None:
        """Stop waiting for what is older than ``wait`` seconds: a record without an outcome is handed over
        ungraded; an outcome without a record is handed over as it is when it says the episode was lost (it never
        finished where it ran) and with its reward only otherwise; a group still short of its size is ended."""
        now = self.clock()
        for key in [k for k, held in self.pending.items() if now - held["at"] >= wait]:
            self._hand_over(key, self.pending.pop(key)["record"], None)
        for key in [k for k, held in self.outcomes.items() if now - held["at"] >= wait]:
            self._hand_over(key, {"lost": False, "context": {"episode": key, "no_record": True}}, self.outcomes.pop(key)["outcome"])
        for group in [g for g, state in self.open_groups.items() if now - state["at"] >= wait]:
            self._close(group)

    def take(self, validation: bool, wait: Optional[float] = None) -> Dict[str, Any]:
        """The records of the groups that ended since the last call (training or validation ones), with the
        group events: the workers' for those groups and, for training, everything the trainer reported.
        ``wait``: also apply :meth:`expire` first (for episodes graded elsewhere)."""
        if wait is not None:
            self.expire(wait)
        groups = [g for g, end in self.ended.items() if end["validation"] == bool(validation)]
        records, events = [], []
        for group in groups:
            end = self.ended.pop(group)
            for record in self.episodes.pop(group, []):
                # An episode that came after its group was handed over is a group of its own with the group's name.
                record.setdefault("context", {}).update(group_id=group.split("__late_")[0], validation=end["validation"])
                records.append(record)
            if end["event"]:
                events.append(end["event"])
        if not validation:
            events, self.events = events + self.events, []
        return {"records": records, "events": events, "discarded": self.discarded}

    def take_metrics(self, step: int, directory: Optional[str] = None, wait: float = DEFAULT_WAIT,
                     validation: bool = False) -> Dict[str, float]:
        """:meth:`take`, written and aggregated here, for a trainer whose process cannot import the agent's code:
        the values of :func:`metrics_of` as plain numbers."""
        return metrics_of(self.take(validation, wait), step, directory, validation)

    def info(self) -> Dict[str, int]:
        return {"groups": len(self.episodes), "ended": len(self.ended), "pending": len(self.pending),
                "outcomes": len(self.outcomes), "discarded": self.discarded}


def metrics_of(taken: Dict[str, Any], step: int, directory: Optional[str] = None, validation: bool = False) -> Dict[str, float]:
    """What a trainer publishes from one :meth:`RecordStore.take`: the records and the group events are written to
    ``directory`` (``step_<N>.jsonl``, ``groups_step_<N>.jsonl``; ``val_`` for validation) and aggregated as the
    agent names them (``agent/rollout/...``, ``val/agent/rollout/...`` for validation). Episodes that were never
    graded count in ``agent/rollout/episodes_ungraded`` (reported only when episodes are graded elsewhere)."""
    from ..agents.rollout.loop.records import PREFIX, summarize

    name = f"{'val_' if validation else ''}step_{int(step)}"
    write(directory, name, taken["records"])
    write(directory, f"groups_{name}", taken["events"])
    scalars, _ = summarize(taken["records"], taken["events"])
    graded = [r["context"]["graded"] for r in taken["records"] if "graded" in (r.get("context") or {})]
    if graded:
        scalars[f"{PREFIX}/episodes_ungraded"] = float(len(graded) - sum(graded))
    if taken["discarded"]:
        scalars[f"{PREFIX}/groups_never_taken"] = float(taken["discarded"])
    prefix = "val/" if validation else ""
    return {prefix + key: float(value) for key, value in scalars.items()}


_handles: Dict[Optional[str], Any] = {}  # this process's handles to the store, by namespace


def store(create: bool = False, namespace: Optional[str] = None, detached: bool = False):
    """The run's store, or None. Only those who add records create it: a trainer that finds none has nothing to
    report. ``namespace``: the Ray namespace it lives in when that is not the caller's own; ``detached``: it
    outlives the process that created it (for a creator that Ray may restart)."""
    if namespace in _handles:
        return _handles[namespace]
    try:
        import ray

        if not ray.is_initialized():
            return None
        if create:
            options: Dict[str, Any] = {"name": STORE_NAME, "get_if_exists": True}
            if namespace:
                options["namespace"] = namespace
            if detached:
                options.update(lifetime="detached", max_restarts=-1)
            _handles[namespace] = ray.remote(num_cpus=0)(RecordStore).options(**options).remote()
        else:
            _handles[namespace] = ray.get_actor(STORE_NAME, namespace=namespace) if namespace else ray.get_actor(STORE_NAME)
    except Exception as e:  # noqa: BLE001 -- best-effort (module docstring)
        if create:
            logger.warning("no record store: %s: %s", type(e).__name__, e)
    return _handles.get(namespace)


def send_pending(trajectory, key: str, context: Optional[Dict[str, Any]] = None, *, namespace: Optional[str] = None,
                 detached: bool = False) -> None:
    """From where an episode ran, when it is graded elsewhere: its record, under the episode's ``key``."""
    try:
        from ..agents.rollout.loop.records import episode_record

        actor = store(create=True, namespace=namespace, detached=detached)
        if actor is not None:
            actor.add_pending.remote(str(key), episode_record(trajectory, {"episode": str(key), **(context or {})}))
    except Exception:  # noqa: BLE001
        logger.exception("could not send the record of episode %s", key)


def write(directory: Optional[str], name: str, rows: List[Dict[str, Any]]) -> None:
    """Append ``rows`` to ``<directory>/<name>.jsonl`` (one JSON object per line); nothing without a directory."""
    if not directory or not rows:
        return
    try:
        os.makedirs(directory, exist_ok=True)
        with open(os.path.join(directory, f"{name}.jsonl"), "a", encoding="utf-8") as f:
            for row in rows:
                f.write(json.dumps(row, default=str) + "\n")
    except Exception:  # noqa: BLE001
        logger.exception("could not write %s records to %s", name, directory)
