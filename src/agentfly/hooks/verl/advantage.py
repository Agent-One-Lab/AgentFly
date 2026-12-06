"""AgentFly's estimators and metrics on a batch of verl's V1 trainer.

verl's rows are keyed ``{uid}_{session}_{index}``: ``uid`` is the prompt (the GRPO group), ``session`` one of the
group's episodes, ``index`` a row of that episode (the main agent's last). The two functions here are what
verl's trainer calls (``trainer/ppo/v1``); both do nothing for a run that does not use AgentFly.

Two sets of episode metrics are published into the trainer's own metrics: ``episode/<name>/mean`` over the
episodes of the batch (the trained ones, :func:`episode_metrics`), and ``agent/rollout/<name>`` over every
episode whose group ended since the last step, dropped groups included (:func:`rollout_metrics`).
"""

import os
from typing import Any, Dict, List, Optional

import numpy as np


def episode_keys(batch_keys: List[str]) -> List[str]:
    """Each row's episode: its key without the row index."""
    return [key.rsplit("_", 1)[0] for key in batch_keys]


ROW_FIELDS = {"agent_name": ("", object), "session_id": (0, np.int64), "session_depth": (0, np.int64),
              "session_reward": (float("nan"), np.float32)}


def attach_row_fields(data, extra_fields: List[Any]) -> None:
    """Put AgentFly's per-row metadata (each row's ``extra_fields["agentfly"]``, written by :mod:`.rows`) into
    ``data.non_tensor_batch`` for the estimators that read it: the agent's name, its session and depth, and the
    session's own reward (not a number where a row has none)."""
    meta = [(extra.get("agentfly") or {}) if isinstance(extra, dict) else {} for extra in extra_fields]
    for name, (missing, dtype) in ROW_FIELDS.items():
        values = [m.get(name, missing) for m in meta]
        data.non_tensor_batch[name] = np.array([missing if v is None else v for v in values], dtype=dtype)


def estimator_advantage(data, batch_keys: List[str], adv_estimator: Any, config: Any) -> Optional[Any]:
    """Advantages and returns from the :mod:`agentfly.algorithms` estimator named ``adv_estimator``, written into
    ``data``; None when the name is not one of AgentFly's (verl's own estimators then apply).

    The estimators read AgentFly's batch layout, so the fields get their names here: ``action_mask`` is verl's
    ``response_mask``, ``batch_idx`` the episode of each row, and the layout is ``per_segment``."""
    from ... import algorithms

    if not algorithms.has_estimator(adv_estimator):
        return None
    episodes = episode_keys(batch_keys)
    index = {key: i for i, key in enumerate(dict.fromkeys(episodes))}
    data.batch["action_mask"] = data.batch["response_mask"]
    data.non_tensor_batch["batch_idx"] = np.array([index[key] for key in episodes], dtype=np.int64)
    data.meta_info["layout"] = "per_segment"
    estimator = algorithms.get_estimator(adv_estimator, "per_segment")
    advantages, returns = estimator(data, config)
    data.batch["advantages"], data.batch["returns"] = advantages, returns
    return data


def episode_metrics(batch_keys: List[str], extra_fields: List[Any]) -> Dict[str, float]:
    """Training-step means of the episodes' metrics (``reward_extra_info``: the reward's extra values, the
    rollout's counters, the hook's checks), one value per episode, as ``episode/<name>/mean``."""
    seen, values = set(), {}
    for key, extra in zip(episode_keys(batch_keys), extra_fields):
        if key in seen or not isinstance(extra, dict):
            continue
        seen.add(key)
        for name, value in (extra.get("reward_extra_info") or {}).items():
            if isinstance(value, (bool, int, float, np.integer, np.floating)):
                values.setdefault(name, []).append(float(value))
    metrics = {f"episode/{name}/mean": float(np.mean(v)) for name, v in values.items()}
    if seen:
        metrics["episode/count"] = float(len(seen))
    return metrics


def records_dir(config: Any) -> Optional[str]:
    """Where the episode records are written: ``agent.run_config.save_records_dir``, by default ``records``
    under the trainer's ``default_local_dir``; an empty value turns writing off."""
    try:
        configured = config.agent.run_config.get("save_records_dir", None)
        if configured is not None:
            return str(configured) or None
        return os.path.join(str(config.trainer.default_local_dir), "records")
    except Exception:  # noqa: BLE001 -- no such config: do not write
        return None


def rollout_metrics(config: Any, step: int, batch_keys: Optional[List[str]] = None, validation: bool = False) -> Dict[str, float]:
    """The metrics of every episode whose group ended since the last call, as the agent names them
    (``agent/rollout/...``; ``val/agent/rollout/...`` for validation), from the hook's record store.

    Training (``batch_keys``: the rows of the step's batch): the groups in the batch are reported as trained,
    and the trainer's and the workers' decisions about groups come out as ``agent/rollout/groups_trained`` and
    ``agent/rollout/groups_dropped/<reason>``. The records and the group events are also written to
    :func:`records_dir` (``step_<N>.jsonl``, ``groups_step_<N>.jsonl``, ``val_step_<N>.jsonl``). Empty when the
    run has no store (no AgentFly worker has finished an episode)."""
    from ..records import metrics_of
    from . import records

    if not validation and batch_keys:
        records.send_group_events(records.TRAINED, {None: sorted({key.split("_")[0] for key in batch_keys})}, step=int(step))
    return metrics_of(records.take(validation), step, records_dir(config), validation)
