"""Rollout metrics — a consumer of the rollout's progress, separated from the loop.

``RolloutMetrics`` publishes a rollout's metrics through the monitor. It does not compute them: an episode's
record and the aggregation of a set of records are in :mod:`.records`, which a trainer's hook uses too, with
its own way of publishing. The loop feeds it:

- :meth:`record_episode` once per episode as it ends (the ``EpisodeEnded`` point), and
- :meth:`record_step` once the whole rollout is drained.

End-of-rollout reporting consumes typed trajectories, not chain runtime dictionaries.
Both strategies supply the same data for timing summaries and slowest-trajectory
logging; the reporting logic can also be tested directly with synthetic trajectories.
"""

import json
import logging
import random
from collections import Counter, defaultdict
from typing import Any, Dict, Iterable, List, Optional

from ....tools.types import ToolResult
from ....utils.monitor import MetricEvent, emit, serialize_for_json
from ...types import Trajectory

logger = logging.getLogger(__name__)


def count_tool_calls(results: Iterable[Optional[ToolResult]]) -> Dict[str, int]:
    """Count recorded attempts by result name, including invalid/error results."""
    return dict(Counter(result.name for result in results if result is not None))


def aggregate_tool_metrics(results: Iterable[Optional[ToolResult]]) -> Dict[str, float]:
    """Average supplied numeric tool metrics under ``tool/<name>/<key>``.

    Consume ToolResults, not runtime Steps, so each rollout can provide its own
    records without assuming a shared step granularity. Missing results and
    non-numeric values are ignored, not treated as zero. Booleans count as 0/1.
    The first-class ``step_reward`` is also included when present, following the
    existing chain aggregation rule. Inputs are never modified.
    """
    acc: Dict[str, List[Any]] = {}
    for result in results:
        if result is None:
            continue
        name = result.name or "tool"
        for key, value in (result.metrics or {}).items():
            acc.setdefault(f"tool/{name}/{key}", []).append(value)
        if result.step_reward is not None:
            acc.setdefault(f"tool/{name}/step_reward", []).append(result.step_reward)

    averages: Dict[str, float] = {}
    for key, values in acc.items():
        nums = [float(value) for value in values if isinstance(value, (int, float, bool))]
        if nums:
            averages[key] = sum(nums) / len(nums)
    return averages


DEFAULT_SUCCESS_THRESHOLD = 1.0
STEP_AXIS = "agent/rollout/step"  # the x axis of everything reported here


def group_rewards(trajectories: Iterable[Trajectory]) -> Dict[str, List[float]]:
    """Group per-rollout rewards by task, keyed by ``group_id``.

    Both strategies stamp every rollout of one task with a shared ``group_id``, so this
    reconstructs the sample set per task. Rollouts without a reward (no reward function,
    or an ungradable attempt) are skipped; a rollout with no ``group_id`` forms its own
    single-sample group rather than being merged with other ungrouped rollouts.
    """
    grouped: Dict[str, List[float]] = defaultdict(list)
    for index, trajectory in enumerate(trajectories):
        if trajectory.reward is None:
            continue
        key = trajectory.group_id if trajectory.group_id is not None else f"__ungrouped_{index}"
        grouped[key].append(float(trajectory.reward))
    return dict(grouped)


def pass_rate_distribution(
    rewards_by_group: Dict[str, List[float]],
    *,
    success_threshold: float = DEFAULT_SUCCESS_THRESHOLD,
) -> Dict[str, Any]:
    """Summarize the per-task pass-rate distribution of one rollout batch.

    With several rollouts per task, each task has a *pass rate* — the fraction of its
    samples reaching ``success_threshold``. The shape of that distribution is what says
    whether a task pool is trainable: a U-shape (mass at 0 and 1) means the pool is
    mostly tasks the policy always fails and tasks it always solves, and a group whose
    samples all score alike gives GRPO no advantage signal at all, so those steps
    contribute nothing to the gradient regardless of how good the mean reward looks.

    Returns the per-group pass rates plus summary fractions. ``frac_zero_advantage``
    and ``reward_std_mean`` read the raw rewards and so stay meaningful for continuous
    rewards, where the threshold-based fractions can be misleading.
    """
    pass_rates: List[float] = []
    reward_stds: List[float] = []
    zero_advantage = 0
    for rewards in rewards_by_group.values():
        passes = sum(1 for reward in rewards if reward >= success_threshold)
        pass_rates.append(passes / len(rewards))
        mean = sum(rewards) / len(rewards)
        variance = sum((reward - mean) ** 2 for reward in rewards) / len(rewards)
        reward_stds.append(variance**0.5)
        if max(rewards) == min(rewards):
            zero_advantage += 1

    num_groups = len(pass_rates)
    if not num_groups:
        return {"pass_rates": [], "num_groups": 0}
    return {
        "pass_rates": pass_rates,
        "num_groups": num_groups,
        "samples_per_task": sum(len(r) for r in rewards_by_group.values()) / num_groups,
        "pass_rate_mean": sum(pass_rates) / num_groups,
        "frac_all_fail": sum(1 for rate in pass_rates if rate == 0.0) / num_groups,
        "frac_all_pass": sum(1 for rate in pass_rates if rate == 1.0) / num_groups,
        "frac_mixed": sum(1 for rate in pass_rates if 0.0 < rate < 1.0) / num_groups,
        "frac_zero_advantage": zero_advantage / num_groups,
        "reward_std_mean": sum(reward_stds) / num_groups,
    }


def fmt_counts(counts: Dict[str, int]) -> str:
    return "{" + ", ".join(f"{k}: {v}" for k, v in sorted(counts.items(), key=lambda kv: -kv[1])) + "}"


def rollout_summary(
    *,
    global_step: Optional[int],
    trajectories: List[Trajectory],
    distribution: Optional[Dict[str, Any]] = None,
    success_threshold: float = DEFAULT_SUCCESS_THRESHOLD,
) -> str:
    """One console line summarizing a rollout batch, from the same values sent as metrics.

    ``distribution`` is :func:`pass_rate_distribution`'s output (``None`` when no task has
    several rollouts, e.g. validation). Loop-policy counters (``no_tool_call_turns``,
    ``nudges``) are shown only when non-zero.
    """
    n = len(trajectories)
    rewards = [t.reward for t in trajectories if t.reward is not None]
    parts = [f"[Rollout] step {global_step}: trajs={n}"]
    if rewards:
        positive = sum(1 for r in rewards if r > 0)
        parts.append(f"reward_mean={sum(rewards) / len(rewards):.3f} reward>0={positive}/{len(rewards)}")
    turns = [t.num_turns for t in trajectories if t.num_turns is not None]
    if turns:
        parts.append(f"turns={sum(turns) / len(turns):.1f}")
    tool_counts = [t.tool_call_counts for t in trajectories if t.tool_call_counts is not None]
    if tool_counts:
        by_tool: Counter = Counter()
        for counts in tool_counts:
            by_tool.update(counts)
        total = sum(by_tool.values())
        parts.append(f"tool_calls={total / len(tool_counts):.1f}/traj {fmt_counts(dict(by_tool))}")
    if distribution:
        parts.append(
            f"| groups({distribution['num_groups']} tasks x {distribution['samples_per_task']:.0f}, "
            f"pass=reward>={success_threshold:g}): all_pass={distribution['frac_all_pass']:.2f} "
            f"all_fail={distribution['frac_all_fail']:.2f} mixed={distribution['frac_mixed']:.2f}"
        )
    finishes = Counter(t.finish_reason for t in trajectories if t.finish_reason)
    if finishes:
        parts.append(f"| finish={fmt_counts(dict(finishes))}")

    def meta_sum(key: str) -> int:
        return sum(int((t.metadata or {}).get(key, 0) or 0) for t in trajectories)

    parts.append(f"capped_turns={meta_sum('capped_turns')}")
    for label, key in (("no_tool_call_turns", "no_tool_call_turns"), ("nudges", "no_tool_call_nudges")):
        value = meta_sum(key)
        if value:
            parts.append(f"{label}={value}")
    times = [t.rollout_time_sec for t in trajectories if t.rollout_time_sec is not None]
    if times:
        parts.append(f"| time(s) avg={sum(times) / len(times):.1f} max={max(times):.1f}")
    return " ".join(parts)


class RolloutMetrics:
    """Emit each report from its supplied data without accumulating chain state."""

    def __init__(self, success_threshold: float = DEFAULT_SUCCESS_THRESHOLD) -> None:
        """``success_threshold`` is the reward at which a single rollout counts as a
        pass for the per-task pass-rate distribution."""
        self.success_threshold = success_threshold

    def record_episode(
        self,
        *,
        global_step: int,
        trajectory: Any,
        info: Any,
    ) -> None:
        """Per-episode reporting (was ``ChainRollout.monitor_chain``).

        Logs the full trajectory + info to the local JSONL sink only — emitting these to
        wandb every chain would cost too much bandwidth.
        """
        evt = MetricEvent(
            sinks=["jsonl"],
            kind="text",
            name="agent/rollout/trajectory",
            value=json.dumps(serialize_for_json(trajectory), indent=2),
            x=global_step,
            x_name="agent/rollout/step",
        )
        emit(evt)

        evt = MetricEvent(
            sinks=["jsonl"],
            kind="text",
            name="agent/rollout/info",
            value=json.dumps(serialize_for_json(info), indent=2),
            x=global_step,
            x_name="agent/rollout/step",
        )
        emit(evt)

    def record_step(
        self,
        *,
        global_step: int,
        trajectories: List[Trajectory],
        records: Optional[List[Dict[str, Any]]] = None,
    ) -> None:
        """Report a completed batch without retaining or mutating its trajectories.

        ``records``: the batch's episode records when the caller has more to say about the episodes than their
        trajectories do (an outcome graded elsewhere, the group they belong to); by default they are built here.

        The values are :func:`.records.summarize` of the batch's episode records (what they are and how missing
        fields count is said there); this method only publishes them, through the monitor, on the rollout's
        axis. Empty batches publish nothing. With the values go two trajectories as text (a random one and the
        slowest; duration ties select the first in the supplied order) and one console line.
        """
        if not trajectories:
            return
        from .records import episode_record, summarize  # here: records builds on this module

        if records is None:
            records = [episode_record(t) for t in trajectories]
        scalars, histograms = summarize(records, success_threshold=self.success_threshold)
        scalars[f"{STEP_AXIS}"] = global_step
        for kind, values in (("scalar", scalars), ("hist", histograms)):
            for name, value in values.items():
                emit(MetricEvent(kind=kind, name=name, value=value, x=global_step, x_name=STEP_AXIS))

        texts = {"agent/rollout/sample_trajectory": random.choice(trajectories)}
        timed_trajectories = [t for t in trajectories if t.rollout_time_sec is not None]
        if timed_trajectories:
            # Its payload matches sample_trajectory and preserves every context segment.
            texts["agent/rollout/slowest_message"] = max(timed_trajectories, key=lambda t: t.rollout_time_sec)
        for name, trajectory in texts.items():
            emit(MetricEvent(kind="text", name=name, value=json.dumps(serialize_for_json(trajectory), indent=2),
                             x=global_step, x_name=STEP_AXIS))

        distribution = {
            name.removeprefix("agent/rollout/group/"): value
            for name, value in scalars.items() if name.startswith("agent/rollout/group/")
        }
        logger.info(
            rollout_summary(
                global_step=global_step,
                trajectories=trajectories,
                distribution=distribution or None,
                success_threshold=self.success_threshold,
            )
        )
