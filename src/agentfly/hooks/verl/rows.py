"""An AgentFly episode as verl rows (``AgentLoopOutput``), one per trainable agent segment."""

import logging
from typing import Any, Dict, List, Optional

import numpy as np

from ...serve.rows import conversion_rows

logger = logging.getLogger(__name__)

# Per-row fields of AgentFly's conversion that the estimators of ``agentfly.algorithms`` read; they travel in
# ``extra_fields["agentfly"]`` (the token arrays become verl's own prompt / response fields).
META_KEYS = ("session_id", "agent_name", "session_reward", "session_depth", "tree_id", "leaf_id", "branch_boundary")


def scalar(value: Any) -> Any:
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray) and value.ndim == 0:
        return value.item()
    return value


def episode_metrics(trajectory) -> Dict[str, float]:
    """The episode's numeric metrics (the reward function's extra values and the rollout's counters)."""
    found = {}
    for key, value in (trajectory.metrics or {}).items():
        value = scalar(value)
        if isinstance(value, (bool, int, float)):
            found[key] = float(value)
    return found


def lost(trajectory) -> bool:
    """Whether the platform lost this episode (the reward marks it ``discard_episode``): it has no outcome, which
    is different from an episode the model did not solve."""
    return bool(float((trajectory.metrics or {}).get("discard_episode", 0) or 0))


def episode_outputs(
    agent, result, *, versions: Optional[List[int]] = None, timing: Optional[Dict[str, float]] = None,
    sampled: Optional[Dict[int, tuple]] = None, main_only: bool = False,
) -> List:
    """The episode in ``result`` (one trajectory) as ``AgentLoopOutput`` rows, the main agent's last.

    A row is one unpadded token sequence. The tokens before the first sampled one are verl's ``prompt_ids``; the
    rest are ``response_ids``, with ``response_mask`` 1 on sampled tokens and 0 on what the environment wrote
    (tool results, user turns), verl's own multi-turn layout. Every row gets the episode's reward and metrics.

    ``sampled`` (the backend's record, with its checks on) adds two metrics over the episode's agent sessions:
    ``rows_match_sampled``, the share whose row starts with exactly the last prompt the session sampled from,
    followed by the ids it sampled or a prefix of them that the row closes early (below 1, training would see
    tokens the model did not sample from); and ``turns_truncated``, the share whose last turn was closed early."""
    from ...verl.experimental.agent_loop.agent_loop import AgentLoopMetrics, AgentLoopOutput

    trajectory = result.trajectories[0]
    reward = float(trajectory.reward or 0.0)
    metrics = episode_metrics(trajectory)
    outputs, dropped, trained = [], 0, 0
    rows = conversion_rows(agent, result)
    if sampled:
        end_of_turn = agent.tokenizer.convert_tokens_to_ids("<|im_end|>") if "<|im_end|>" in agent.tokenizer.get_vocab() else agent.tokenizer.eos_token_id
        per_session = {}
        for row in rows:
            session = int(scalar(row["arrays"].get("session_id", row["meta"].get("session_id", 0))))
            per_session.setdefault(session, []).append(np.asarray(row["arrays"]["input_ids"]).tolist())
        checked = [s for s in sampled if len(per_session.get(s, [])) == 1]  # a folded session has several rows
        if checked:
            same = cut = 0
            for s in checked:
                row, (prompt, turn) = per_session[s][0], sampled[s]
                kept = row[len(prompt) :]
                shared = next((i for i, (a, b) in enumerate(zip(kept, turn)) if a != b), min(len(kept), len(turn)))
                # The row may end the turn early: an agent that keeps only the first action of a turn
                # (``truncate_history_at_action``) drops what the model sampled after it, and the template closes
                # the turn there. The kept part must still be exactly what was sampled.
                ended_early = shared < len(turn) and shared > 0 and (shared == len(kept) or kept[shared] == end_of_turn)
                if row[: len(prompt)] == prompt and (shared == len(turn) or ended_early):
                    same += 1
                    cut += ended_early
                    continue
                at = next((i for i, (a, b) in enumerate(zip(row, prompt + turn)) if a != b), min(len(row), len(prompt) + len(turn)))
                logger.warning(
                    "session %d of episode %s: its row differs from what it sampled at token %d (prompt %d, sampled %d, row %d): row %r, sampled %r",
                    s, trajectory.episode_id, at, len(prompt), len(turn), len(row),
                    agent.tokenizer.decode(row[max(at - 12, 0) : at + 12]), agent.tokenizer.decode((prompt + turn)[max(at - 12, 0) : at + 12]),
                )
            metrics["rows_match_sampled"] = same / len(checked)
            metrics["turns_truncated"] = cut / len(checked)
    for row in rows:
        arrays, meta = row["arrays"], row["meta"]
        if main_only and int(scalar(arrays.get("session_id", meta.get("session_id", 0)))) != 0:
            continue  # a subagent on the frozen endpoint: not sampled from the trained model, so not trained
        ids = np.asarray(arrays["input_ids"]).astype(np.int64)
        mask = np.asarray(arrays["action_mask"]).astype(np.int64)
        # Train only on tokens the engine sampled and reported a log-probability for. The conversion's mask can
        # also cover tokens the model never produced: the end-of-turn token the template adds after a turn that
        # stopped at its token limit, or a turn whose text was re-encoded. Those are left out here and counted.
        engine = arrays.get("engine_log_probs")
        if engine is None or np.asarray(engine).shape != ids.shape:
            raise ValueError(f"row has no engine log-probabilities (fields: {sorted(arrays)}); set rollout.calculate_log_probs=True")
        engine = np.asarray(engine, dtype=np.float32)
        unsampled = (mask > 0) & ~np.isfinite(engine)
        dropped += int(unsampled.sum())
        trained += int((mask > 0).sum())
        mask = np.where(unsampled, 0, mask)
        sampled = np.flatnonzero(mask)
        if len(sampled) == 0:
            continue
        first = int(sampled[0])
        log_probs = np.where(mask > 0, np.nan_to_num(engine), 0.0)[first:].tolist()
        agentfly = {key: scalar(arrays[key]) if key in arrays else meta[key] for key in META_KEYS if key in arrays or key in meta}
        extra = {"reward_extra_info": dict(metrics), "agentfly": agentfly, "turn_scores": [], "tool_rewards": []}
        if versions is not None:
            extra["min_global_steps"], extra["max_global_steps"] = int(versions[0]), int(versions[1])
        outputs.append(AgentLoopOutput(
            prompt_ids=ids[:first].tolist(), response_ids=ids[first:].tolist(), response_mask=mask[first:].tolist(),
            response_logprobs=log_probs, reward_score=reward, num_turns=int(trajectory.num_turns or 0),
            metrics=AgentLoopMetrics(**(timing or {})), extra_fields=extra,
        ))
    for output in outputs:  # the share of the conversion's trainable tokens that had no engine log-probability
        output.extra_fields["reward_extra_info"]["tokens_not_sampled"] = dropped / max(trained, 1)
    # verl reads the episode's outcome from its last row: the main agent's last segment goes there.
    outputs.sort(key=lambda o: int(o.extra_fields["agentfly"].get("session_id", 0)) == 0)
    return outputs
