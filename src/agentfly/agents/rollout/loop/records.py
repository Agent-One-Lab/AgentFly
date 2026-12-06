"""Episode records and their aggregation: what the agent recorded, and the values computed from a set of records.

Three separate jobs (the third is not here):

- **Record.** :func:`episode_record` is what an episode leaves behind: the trajectory's own fields without its
  conversations, plus ``lost``. It holds only what the agent side knows. Whoever runs the episode may add what
  *it* knows under ``context`` (a trainer's hook: validation or training, the training step).
- **Group events.** What happened to a group of episodes is decided after its episodes finished, by whoever
  decides it (a hook's worker: too few healthy episodes; a trainer: no variance, too stale, trained). Each
  writes a :func:`group_event`; it is not a field of the episode.
- **Aggregate.** :func:`summarize` turns a set of records (and group events) into named values. It does no I/O:
  which records go in, and where the values go, is the caller's choice (publish: the monitor for a direct run,
  a trainer's own metrics in a hook).

The names are the ones ``RolloutMetrics.record_step`` has always reported (``agent/rollout/...``).
"""

from collections import Counter
from typing import Any, Dict, Iterable, List, Optional, Tuple

from .metrics import DEFAULT_SUCCESS_THRESHOLD, pass_rate_distribution

PREFIX = "agent/rollout"

# Reasons a group was not trained on, by who decides them (the vocabulary of ``group_event``; others are allowed).
TRAINED = "trained"
DROPPED = "dropped"


def is_lost(trajectory) -> bool:
    """Whether the platform lost the episode: its reward function marked it ``discard_episode``. Such an episode
    has no outcome, which is different from an episode the model did not solve."""
    return bool(float((getattr(trajectory, "metrics", None) or {}).get("discard_episode", 0) or 0))


def episode_record(trajectory, context: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """The episode as a plain, JSON-ready record: every field of the trajectory except its conversations, the
    number of segments, and ``lost``. ``context`` is what the caller knows about the episode and the agent does
    not (for example ``{"validation": False, "step": 12}``); it is stored as given."""
    record = trajectory.model_dump(mode="json", exclude={"segments"})
    record["num_segments"] = len(trajectory.segments)
    record["lost"] = is_lost(trajectory)
    record["context"] = dict(context or {})
    return record


def group_event(group_id: str, fate: str, reason: Optional[str] = None, **fields: Any) -> Dict[str, Any]:
    """What happened to a group, written by whoever decided it: ``fate`` is ``"trained"`` or ``"dropped"``,
    ``reason`` says why it was dropped (``"unhealthy"``, ``"no_signal"``, ``"no_variance"``, ``"stale"``, ...)."""
    return {"group_id": group_id, "fate": fate, "reason": reason, **fields}


def _mean(values: List[float]) -> float:
    return sum(values) / len(values)


def _turn_and_tool_averages(prefix: str, turn_counts: List[int], tool_counts: List[Dict[str, int]]) -> Dict[str, float]:
    values: Dict[str, float] = {}
    if turn_counts:
        values[f"{prefix}/avg_turns"] = _mean(turn_counts)
    if tool_counts:
        by_tool: Counter = Counter()
        for counts in tool_counts:
            by_tool.update(counts)
        values[f"{prefix}/avg_tool_calls"] = sum(by_tool.values()) / len(tool_counts)
        for tool, count in by_tool.items():
            values[f"{prefix}/tool_calls/{tool}"] = count / len(tool_counts)
    return values


def group_rewards(records: Iterable[Dict[str, Any]]) -> Dict[str, List[float]]:
    """The records' rewards by group; a record without a group is a group of its own, one without a reward is
    left out (as :func:`.metrics.group_rewards` does for trajectories)."""
    grouped: Dict[str, List[float]] = {}
    for index, record in enumerate(records):
        if record.get("reward") is None:
            continue
        # The caller's group when it gave one (``context["group_id"]``): a trainer that runs each episode as a
        # call of its own knows the training group, and the agent then gave every episode a group to itself.
        group = (record.get("context") or {}).get("group_id", record.get("group_id"))
        key = group if group is not None else f"__ungrouped_{index}"
        grouped.setdefault(key, []).append(float(record["reward"]))
    return grouped


def summarize(
    records: Iterable[Dict[str, Any]],
    group_events: Iterable[Dict[str, Any]] = (),
    *,
    success_threshold: float = DEFAULT_SUCCESS_THRESHOLD,
) -> Tuple[Dict[str, float], Dict[str, List[float]]]:
    """``(scalars, histograms)`` of a set of episode records, under ``agent/rollout/...``.

    Lost episodes are counted (``episodes_lost``) and left out of every mean: they have no outcome. Missing
    fields are left out of their own average; a measured zero is included. The group mix is reported only when
    some group has several episodes. ``group_events`` add ``groups_trained`` and ``groups_dropped/<reason>``.
    Nothing is reported for an empty set except the counts given by ``group_events``.
    """
    records = list(records)
    episodes = [r for r in records if not r.get("lost")]
    scalars: Dict[str, float] = {}
    histograms: Dict[str, List[float]] = {}
    if records:
        scalars[f"{PREFIX}/episodes"] = float(len(episodes))
        scalars[f"{PREFIX}/episodes_lost"] = float(len(records) - len(episodes))
    if episodes:
        times = [r["rollout_time_sec"] for r in episodes if r.get("rollout_time_sec") is not None]
        if times:
            scalars[f"{PREFIX}/time/min"], scalars[f"{PREFIX}/time/max"] = min(times), max(times)
            scalars[f"{PREFIX}/time/avg"] = _mean(times)
        scalars[f"{PREFIX}/avg_segments"] = _mean([r.get("num_segments", 0) for r in episodes])
        scalars.update(_turn_and_tool_averages(
            PREFIX,
            [r["num_turns"] for r in episodes if r.get("num_turns") is not None],
            [r["tool_call_counts"] for r in episodes if r.get("tool_call_counts") is not None],
        ))
        # Subagent sessions (the entries after the main agent's): how many per episode, and the same averages per agent.
        subagents = [entry for r in episodes for entry in (r.get("sessions") or [])[1:]]
        if subagents:
            scalars[f"{PREFIX}/avg_subagents"] = len(subagents) / len(episodes)
            by_agent: Dict[str, List[Dict[str, Any]]] = {}
            for entry in subagents:
                by_agent.setdefault(entry.get("agent") or "subagent", []).append(entry)
            for agent, entries in by_agent.items():
                scalars.update(_turn_and_tool_averages(
                    f"{PREFIX}/{agent}",
                    [e["turns"] for e in entries if e.get("turns") is not None],
                    [e["tool_call_counts"] for e in entries if e.get("tool_call_counts") is not None],
                ))
        rewards = [r["reward"] for r in episodes if r.get("reward") is not None]
        if rewards:
            scalars[f"{PREFIX}/reward"] = _mean(rewards)
        # Every numeric value the episodes carry (the reward function's, the tools'); booleans and text are not averaged.
        by_name: Dict[str, List[float]] = {}
        for r in episodes:
            for name, value in (r.get("metrics") or {}).items():
                if isinstance(value, (int, float)) and not isinstance(value, bool):
                    by_name.setdefault(name, []).append(value)
        for name, values in by_name.items():
            scalars[f"{PREFIX}/{name}"] = _mean(values)
        grouped = group_rewards(episodes)
        if max((len(v) for v in grouped.values()), default=0) >= 2:
            distribution = pass_rate_distribution(grouped, success_threshold=success_threshold)
            histograms[f"{PREFIX}/group/pass_rate_hist"] = distribution.pop("pass_rates")
            for name, value in distribution.items():
                scalars[f"{PREFIX}/group/{name}"] = float(value)
    fates: Counter = Counter()
    for event in group_events:
        if event.get("fate") == TRAINED:
            fates[f"{PREFIX}/groups_trained"] += 1
        else:
            fates[f"{PREFIX}/groups_dropped/{event.get('reason') or 'unknown'}"] += 1
    scalars.update({name: float(count) for name, count in fates.items()})
    return scalars, histograms
