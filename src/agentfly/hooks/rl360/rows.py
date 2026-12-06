"""An AgentFly episode as rows for RL360's trainer (its ``Sample`` layout), from the backend's session records."""

from typing import Any, Dict, List

import numpy as np


def record_rows(backend, result) -> List[Dict[str, Any]]:
    """One row per agent session from the backend's records, in RL360's ``Sample`` layout: ``tokens``; the
    response window (``response_length`` tokens at the end) with ``loss_mask``, ``rollout_log_probs``,
    ``output_versions`` and ``penalty_mask``; ``routed_experts`` as the client's bytes (``r3_*`` in ``meta`` say
    how to read them); ``rollout_support`` in ``meta`` when the engine reported it. ``kind`` is "task" for the
    main agent and "subagent" for the others, in session order."""
    rows = []
    for trajectory in result.trajectories:
        records = backend.session_records(f"{trajectory.episode_id}:")
        for key in sorted(records, key=lambda k: int(k.rsplit(":", 1)[1])):
            session, buffer = records[key], records[key].buffer
            if buffer is None:
                continue
            session_id = int(key.rsplit(":", 1)[1])
            meta = {
                "episode_id": trajectory.episode_id, "session_id": session_id,
                "kind": "task" if session_id == 0 else "subagent",
                "response_length": len(buffer.response_ids), "calls": session.calls, "aborted": session.aborted,
                "r3_rows": int(buffer.r3_next_row), "r3_bytes_per_row": int(buffer.r3_bytes_per_row),
                "r3_shape": list(buffer.r3_shape) if buffer.r3_shape else None, "r3_error": buffer.r3_history_error,
                "r3_verified": bool(buffer.r3_history_verified),
            }
            if any(item is not None for item in buffer.response_support):
                meta["rollout_support"] = list(buffer.response_support)
            arrays = {
                "tokens": np.asarray(buffer.input_ids(), dtype=np.int32),
                "loss_mask": np.asarray(buffer.response_mask, dtype=np.uint8),
                "rollout_log_probs": np.asarray(buffer.response_lps, dtype=np.float32),
                "output_versions": np.asarray(buffer.response_versions, dtype=np.int64),
                "penalty_mask": np.asarray(buffer.penalty_mask, dtype=np.float32),
                "routed_experts": np.frombuffer(buffer.r3_uint8_bytes(), dtype=np.uint8),
            }
            rows.append({"arrays": arrays, "meta": meta})
    return rows
