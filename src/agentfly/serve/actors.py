"""The service as Ray actors, for a harness that itself runs in a Ray cluster (a trainer's rollout workers).

No process is started in advance and nothing is addressed by host and port. A worker asks for the episode actor
of its own node (:func:`episode_actor`); Ray creates it on first use and hands every later caller on that node
the same one. The actor wraps the :class:`~agentfly.serve.episodes.EpisodeService` its factory builds, so a
node's episodes run in one process next to that node's engines. Episode rows return through Ray's object store
(shared memory on the same node), not through files.

The service publishes no metrics. Each finished episode's record goes to the hooks' record store
(:mod:`agentfly.hooks.records`, one more named actor that the episode actors create), where the trainer that
grades the episodes adds their outcomes and takes the records at each training step (:func:`records_store`).

The actors are named, live in the ``agentfly`` namespace, are detached (they outlive the worker that created
them) and are restarted by Ray if their process dies; the episodes a dead actor held are lost, and their callers'
calls fail. Their environment is the ``env`` given at creation, on top of the cluster job's own.

The actors can run on another Python than the cluster's workers (``python``: AgentFly's own environment, which
then needs the cluster's Ray version on its path). The caller's environment may hold other package versions,
numpy among them, and arrays pickled by one numpy major version do not load in the other. So what crosses is plain
data: requests and responses are JSON-like, and rows travel in the portable form of :func:`portable_rows`.

Importing this module does not import Ray's actor machinery or the agent stack; that happens in the actors.
"""

import asyncio
import traceback
import json
import importlib
import os
from typing import Any, Callable, Dict, List, Optional

NAMESPACE = "agentfly"


def load(reference: str) -> Callable:
    """``pkg.mod:function`` -> the function."""
    module, _, name = reference.partition(":")
    return getattr(importlib.import_module(module), name)


def portable_rows(rows: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """``rows`` with every array as ``{"dtype", "data"}`` (its dtype string and bytes): readable by any numpy."""
    return [{"meta": row["meta"],
             "arrays": {name: {"dtype": value.dtype.str, "data": value.tobytes()} for name, value in row["arrays"].items()}}
            for row in rows]


def load_rows(rows: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """The inverse of :func:`portable_rows` (the arrays are read-only views of the bytes)."""
    import numpy as np

    return [{"meta": row["meta"],
             "arrays": {name: np.frombuffer(value["data"], dtype=np.dtype(value["dtype"])) for name, value in row["arrays"].items()}}
            for row in rows]


class EpisodeActor:
    """A node's episodes. ``factory`` (``pkg.mod:function``) builds the :class:`EpisodeService`; it can read
    ``AGENTFLY_NODE_IP`` (this node's address) to find the node's engines. ``records``: send each finished
    episode's record to the record store (:mod:`agentfly.hooks.records`)."""

    def __init__(self, factory: str, records: bool = True):
        import ray

        os.environ.setdefault("AGENTFLY_NODE_IP", ray.util.get_node_ip_address())
        self.service = load(factory)()
        # Where this actor's code comes from, for the job log: a run that was started from a frozen copy of the
        # code must show that copy here, also after Ray restarted the actor.
        import agentfly

        module = importlib.import_module(factory.partition(":")[0])
        print(f"[agentfly] episode actor on {os.environ['AGENTFLY_NODE_IP']}: agentfly from "
              f"{os.path.dirname(agentfly.__file__)}, {factory} from {os.path.dirname(module.__file__)}", flush=True)
        if records:
            self.service.on_episode_end = self.episode_ended

    def episode_ended(self, episode) -> None:
        """Send the finished episode's record to the record store, under the episode's key (not awaited: records
        never hold an episode up). The episode is graded by whoever asked for it, who tells the store."""
        from ..hooks.records import send_pending
        from .metrics import episode_version

        version = episode_version(self.service.agent.llm_engine, episode.result)
        for index, trajectory in enumerate(episode.result.trajectories):
            key = episode.key if index == 0 else f"{episode.key}#{index}"
            send_pending(trajectory, key, {"version": version}, namespace=NAMESPACE, detached=True)
        self.save_trajectories(episode, version)

    def save_trajectories(self, episode, version) -> None:
        """With AGENTFLY_SERVE_TRAJECTORY_DIR set, write the finished episode's full trajectories (every agent's
        messages) to ``<dir>/<episode key>.json``, with the weight version it finished under. The outcome is not
        known here: the harness grades after the episode (it records episode key and reward on its side)."""
        directory = os.environ.get("AGENTFLY_SERVE_TRAJECTORY_DIR")
        if not directory:
            return
        try:
            os.makedirs(directory, exist_ok=True)
            record = {"episode": episode.key, "version": version,
                      "trajectories": [t.model_dump(mode="json") for t in episode.result.trajectories]}
            with open(os.path.join(directory, f"{episode.key}.json"), "w", encoding="utf-8") as f:
                json.dump(record, f)
        except Exception:  # noqa: BLE001 -- a failed write must not cost the episode
            traceback.print_exc()

    async def next_response(self, key: str, request: Dict[str, Any]) -> Dict[str, Any]:
        return await self.service.next_response(str(key), request)

    async def rows(self, key: str) -> List[Dict[str, Any]]:
        """The episode's training rows in portable form (:func:`portable_rows`); the episode is released."""
        rows = await self.service.rows(str(key))
        return await asyncio.to_thread(portable_rows, rows)

    async def release(self, key: str) -> bool:
        return self.service.release(str(key))

    async def info(self) -> Dict[str, Any]:
        import ray

        return {"episodes": len(self.service.episodes), "pid": os.getpid(),
                "node": ray.util.get_node_ip_address()}


def runtime_env(env: Optional[Dict[str, str]], python: Optional[str]) -> Dict[str, Any]:
    out: Dict[str, Any] = {"env_vars": {k: str(v) for k, v in (env or {}).items()}}
    if python:
        out["py_executable"] = python
    return out


def episode_actor(factory: str, *, env: Optional[Dict[str, str]] = None, records: bool = True,
                  num_cpus: float = 2.0, python: Optional[str] = None):
    """The episode actor of the caller's node, created if it does not exist yet. Call it from a Ray worker.
    The arguments take effect when the actor is created; every later caller gets that actor as it is.
    ``python``: the interpreter the actor runs on (default: the workers' own)."""
    import ray
    from ray.util.scheduling_strategies import NodeAffinitySchedulingStrategy

    node = ray.get_runtime_context().get_node_id()
    return ray.remote(EpisodeActor).options(
        name=f"agentfly-episodes-{node}", namespace=NAMESPACE, get_if_exists=True, lifetime="detached",
        max_restarts=-1, max_concurrency=10000, num_cpus=num_cpus,
        scheduling_strategy=NodeAffinitySchedulingStrategy(node, soft=False),
        runtime_env=runtime_env(env, python),
    ).remote(factory, records)


def records_store():
    """The run's record store as the episode actors created it (:mod:`agentfly.hooks.records`), or None."""
    from ..hooks.records import store

    return store(namespace=NAMESPACE)
