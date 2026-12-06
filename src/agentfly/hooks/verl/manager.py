"""verl's agent-loop worker with AgentFly's rule for groups that lost episodes to the platform."""

import asyncio
import logging
import math

import ray
import transfer_queue as tq

from ...verl.experimental.agent_loop.agent_loop import AgentLoopWorker
from ...verl.trainer.ppo.v1.agent_loop_tq import AgentLoopManagerTQ, AgentLoopWorkerTQ, apply_greedy_sampling_params
from .credit import select_rows
from .records import send_group_end

logger = logging.getLogger(__name__)

# verl's V1 worker class. It cannot be subclassed: verl wraps it as a Ray actor, so the module's name for it is the
# actor factory, Ray ships the class itself by value, and its own ``super().__init__()`` then fails in a subclass
# ("obj must be an instance or subtype of type"). The class below extends the plain parent and takes the V1
# worker's methods as they are.
_V1Worker = AgentLoopWorkerTQ.__ray_actor_class__


class AgentFlyAgentLoopWorkerBase(AgentLoopWorker):
    """verl's V1 agent-loop worker, except for how a group ends.

    verl marks a group ``failure`` when any of its episodes raised, and ``finished`` otherwise. Here an episode
    the platform lost returns no rows (:class:`~.agent_loop.AgentFlyAgentLoop`); the group is ``finished`` when
    at least ``ceil(agent.run_config.min_healthy_fraction * n)`` episodes returned rows (0.75 by default: 6 of 8)
    and none raised, and ``failure`` otherwise, which makes the trainer drop it and issue a new prompt.
    """

    def __init__(self, *args, **kwargs):  # as AgentLoopWorkerTQ.__init__
        super().__init__(*args, **kwargs)
        tq.init()
        self.background_tasks = set()
        self._held = {}  # uid -> {episode -> (rows, kwargs)}: a group's rows waiting for the group to finish

    generate_sequences = _V1Worker.generate_sequences
    _store_outputs = _V1Worker._agent_loop_postprocess  # writes the episode's rows to TransferQueue

    def _credit_agents(self) -> list:
        """The agents with a score of their own (``algorithm.estimator_kwargs.credit_agents``), when the rows of a
        group are to be selected by it (``credit_rows_only``, default on); else empty."""
        kwargs = self.config.algorithm.get("estimator_kwargs", None) or {}
        return list(kwargs.get("credit_agents") or ()) if kwargs.get("credit_rows_only", True) else []

    async def _agent_loop_postprocess(self, output, validate, **kwargs) -> bool:
        outputs = output if isinstance(output, list) else [output]
        if not validate and self._credit_agents():
            # held until the group is complete: which rows are trained depends on the whole group (.credit)
            self._held.setdefault(kwargs["uid"], {})[kwargs["session_id"]] = (outputs, kwargs)
        else:
            await self._store_outputs(output, validate, **kwargs)
        return len(outputs) > 0

    async def _store_group(self, uid) -> bool:
        """Write a finished group's held rows to TransferQueue, after the selection of :func:`.credit.select_rows`.
        False when the group carries no training signal: nothing is written, and the group is to be dropped."""
        held = self._held.pop(uid, {})
        sessions = sorted(held)
        kept = select_rows([held[s][0] for s in sessions], self._credit_agents())
        if kept is None:
            logger.info(f"group {uid}: equal outcomes and no difference in the credited agents' scores; dropping it")
            return False
        total, stored = sum(len(held[s][0]) for s in sessions), sum(len(rows) for rows in kept)
        if stored < total:
            logger.info(f"group {uid}: equal outcomes, {stored} of {total} rows kept (the credited agents')")
        for session, rows in zip(sessions, kept):
            if rows:
                await self._store_outputs(rows, False, **held[session][1])
        return True

    async def _run_prompt(self, prompt: dict, sampling_params: dict, trajectory: dict, trace: bool = False) -> None:
        # verl's _run_prompt, with the healthy-episode count added where it sets the group's status.
        uid, partition_id = prompt["uid"], "train" if not trajectory["validate"] else "val"
        await tq.async_kv_put(key=uid, partition_id=partition_id, tag={"status": "running"})
        tasks = []
        try:
            config = self.config.actor_rollout_ref.rollout
            n = prompt.pop("__rollout_n__", config.n if not trajectory["validate"] else config.val_kwargs.n)
            do_sample = prompt.pop("__do_sample__", True)
            run_sampling_params = dict(sampling_params)
            if not trajectory["validate"] and not do_sample:
                apply_greedy_sampling_params(run_sampling_params)
            tasks = [
                asyncio.create_task(
                    self._run_agent_loop(run_sampling_params, trajectory=trajectory, trace=trace, session_id=i, **prompt)
                )
                for i in range(n)
            ]
            results = await asyncio.gather(*tasks, return_exceptions=True)
            errors = [r for r in results if isinstance(r, BaseException)]
            healthy = sum(1 for r in results if r is True)
            fraction = float(self.config.agent.run_config.get("min_healthy_fraction", 0.75))
            needed = 1 if trajectory["validate"] else max(1, math.ceil(fraction * n))
            for error in errors:
                logger.error(f"Error in _run_prompt for uid={uid}", exc_info=(type(error), error, error.__traceback__))
            dropped = None  # why this worker dropped the group, for the all-episodes metrics (.records)
            if errors or healthy < needed:
                if not errors:
                    logger.warning(f"group {uid}: {healthy} of {n} episodes healthy, {needed} needed; dropping it")
                status, dropped = "failure", "error" if errors else "unhealthy"
            else:
                # the rows go in before the status: a finished group can be sampled at once
                status = "finished" if trajectory["validate"] or not self._credit_agents() or await self._store_group(uid) else "failure"
                dropped = None if status == "finished" else "no_signal"
            self._held.pop(uid, None)
            send_group_end(uid, trajectory["validate"], dropped)
            await tq.async_kv_put(key=uid, partition_id=partition_id, tag={"status": status})
        except Exception as e:
            self._held.pop(uid, None)
            logger.exception(f"Error in _run_prompt: {e}")
            if tasks:
                await asyncio.gather(*tasks, return_exceptions=True)
            send_group_end(uid, trajectory["validate"], "error")
            await tq.async_kv_put(key=uid, partition_id=partition_id, tag={"status": "failure"})


AgentFlyAgentLoopWorker = ray.remote(AgentFlyAgentLoopWorkerBase)


class AgentFlyAgentLoopManager(AgentLoopManagerTQ):
    """verl's agent-loop manager with :class:`AgentFlyAgentLoopWorkerBase` workers
    (``actor_rollout_ref.rollout.agent.agent_loop_manager_class``)."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.agent_loop_workers_class = AgentFlyAgentLoopWorker
