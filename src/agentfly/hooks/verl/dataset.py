"""The dataset of an AgentFly run on verl's V1 trainer (``data.custom_cls``)."""

import json
import os
from typing import Any, Dict, List, Union

import numpy as np
import torch
from torch.utils.data import Dataset

from ...agents.utils.messages import row_to_messages


def portable(value: Any) -> Any:
    """``value`` as JSON can carry it (parquet rows hold numpy arrays and scalars)."""
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    raise TypeError(f"{type(value).__name__} is not JSON serializable")


class AgentFlyDataset(Dataset):
    """Task rows from ``.json``, ``.jsonl`` or ``.parquet`` files.

    Each item carries the row twice: ``agent_item`` is what the agent runs (the row through
    :func:`row_to_messages`, as one JSON string, so it crosses verl's batching and sample store unchanged), and
    ``raw_prompt`` is its conversation, which verl's own code expects on every row. The agent loop reads
    ``agent_item`` (:class:`~.agent_loop.AgentFlyAgentLoop`).
    """

    def __init__(self, data_files: Union[str, List[str]], tokenizer=None, processor=None, config=None, max_samples: int = -1):
        self.data: List[Dict[str, Any]] = []
        self.sources: List[str] = []
        for path in [data_files] if isinstance(data_files, str) else list(data_files):
            path = os.path.expanduser(path)
            if path.endswith(".parquet"):
                import pandas as pd

                rows = pd.read_parquet(path).to_dict(orient="records")
            elif path.endswith(".jsonl"):
                with open(path, encoding="utf-8") as f:
                    rows = [json.loads(line) for line in f if line.strip()]
            elif path.endswith(".json"):
                with open(path, encoding="utf-8") as f:
                    rows = json.load(f)
            else:
                raise ValueError(f"Unsupported data file (want .json, .jsonl or .parquet): {path}")
            self.data.extend(rows)
            self.sources.extend([os.path.basename(path)] * len(rows))
        if 0 < max_samples < len(self.data):
            keep = np.random.choice(len(self.data), max_samples, replace=False)
            self.data, self.sources = [self.data[i] for i in keep], [self.sources[i] for i in keep]
        print(f"AgentFlyDataset: {len(self.data)} rows")

    def __len__(self) -> int:
        return len(self.data)

    def __getitem__(self, index: int) -> Dict[str, Any]:
        item = row_to_messages(self.data[index])
        return {
            "agent_item": json.dumps(item, default=portable),
            "raw_prompt": json.loads(json.dumps(item["messages"], default=portable)),
            "data_source": str(item.get("data_source", self.sources[index])),
            "index": index,
            "extra_info": {"index": index},
            "reward_model": {},
            "dummy_tensor": torch.tensor([0], dtype=torch.uint8),
        }
