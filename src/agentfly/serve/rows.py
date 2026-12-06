"""An episode's training rows, and their binary form for the wire.

A row is one agent session as the trainer's conversion makes it (:meth:`BaseAgent.to_verl_dataproto`): arrays per
token (``input_ids``, ``action_mask``, log-probs and whatever else the backend recorded) without padding, and
``meta`` (session id, agent name, depth, ...). The binary form is one compressed ``.npz``: the arrays under
``<row>.<name>`` and a JSON header with each row's ``meta``.
"""

import io
import json
from typing import Any, Dict, List

import numpy as np


def episode_rows(agent, result) -> List[Dict[str, Any]]:
    """The episode's rows. A backend that records what its trainer needs makes them itself
    (``backend.episode_rows(result)``, e.g. :class:`agentfly.hooks.rl360.backend.TitoBackend`); otherwise they are
    AgentFly's conversion for verl."""
    own = getattr(agent.llm_engine, "episode_rows", None)
    if own is not None:
        return own(result)
    return conversion_rows(agent, result)


def conversion_rows(agent, result) -> List[Dict[str, Any]]:
    for trajectory in result.trajectories:
        if trajectory.reward is None:
            trajectory.reward = 0.0  # the harness grades the episode; the conversion needs a number
    if agent.tokenizer.pad_token_id is None:
        agent.tokenizer.pad_token_id = agent.tokenizer.eos_token_id  # as the trainer sets it; rows are unpadded
    proto = agent.to_verl_dataproto(result)
    batch, extra = proto.batch, proto.non_tensor_batch
    keep = batch["attention_mask"].bool()
    count, length = keep.shape
    rows = []
    for i in range(count):
        arrays = {}
        for name, value in batch.items():
            if name == "attention_mask":
                continue
            per_token = value.dim() >= 2 and value.shape[1] == length
            arrays[name] = (value[i][keep[i]] if per_token else value[i]).cpu().numpy()
        meta = {}
        for name, value in extra.items():
            item = value[i] if len(value) == count else None
            if isinstance(item, (str, int, float, bool, np.integer, np.floating, np.bool_)):
                meta[name] = item.item() if isinstance(item, np.generic) else item
        rows.append({"arrays": arrays, "meta": meta})
    return rows


def encode(rows: List[Dict[str, Any]]) -> bytes:
    header = [{"meta": row["meta"], "arrays": sorted(row["arrays"])} for row in rows]
    arrays = {f"{i}.{name}": value for i, row in enumerate(rows) for name, value in row["arrays"].items()}
    arrays["header"] = np.frombuffer(json.dumps(header).encode(), dtype=np.uint8)
    buffer = io.BytesIO()
    np.savez_compressed(buffer, **arrays)
    return buffer.getvalue()


def decode(data: bytes) -> List[Dict[str, Any]]:
    with np.load(io.BytesIO(data), allow_pickle=False) as archive:
        header = json.loads(archive["header"].tobytes().decode())
        return [
            {"meta": row["meta"], "arrays": {name: archive[f"{i}.{name}"] for name in row["arrays"]}}
            for i, row in enumerate(header)
        ]
