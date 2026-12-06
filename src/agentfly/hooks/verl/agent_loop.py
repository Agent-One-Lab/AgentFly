"""verl's agent loop for AgentFly: one AgentFly episode per call."""

import asyncio
import json
import logging
import os
import time
from typing import Any, Dict

from omegaconf import OmegaConf

from ...verl.experimental.agent_loop.agent_loop import AgentLoopBase
from .rows import episode_outputs, lost
from .records import send_episode

logger = logging.getLogger(__name__)

# The agent of this worker process, built on the first episode. Episodes share it, as they do in agentfly.serve.
_AGENT = None


def plain(config) -> Any:
    return OmegaConf.to_container(config, resolve=True) if OmegaConf.is_config(config) else config


def worker_agent(config, client):
    """The process's agent, from the training config's ``agent.init_config``, with verl's client as its engine."""
    global _AGENT
    if _AGENT is None:
        from ...agents import AutoAgent

        init = plain(config.agent.init_config)
        if not init.get("reward_name") and not init.get("reward_fn"):
            raise ValueError("Set agent.init_config.reward_name to the reward to train with.")
        init["backend_config"] = {**(init.get("backend_config") or {}), "backend": "verl_client"}
        _AGENT = AutoAgent.from_config(init)
    _AGENT.llm_engine.bind(client)
    return _AGENT


class AgentFlyAgentLoop(AgentLoopBase):
    """Runs the dataset row's task as one AgentFly episode (main agent, subagents, tools, reward) and returns its
    rows. verl calls this once per episode; ``actor_rollout_ref.rollout.n`` calls on one prompt make a group.

    An episode the platform lost returns no rows, so it is left out of its group
    (:class:`~.manager.AgentFlyAgentLoopWorker` then decides whether enough of the group is left). Any other
    exception propagates and fails the group.
    """

    merges_context_messages = False  # AgentFly renders its own prompts; verl's Continuous Token builder is unused

    async def run(self, sampling_params: Dict[str, Any], **kwargs):
        agent = worker_agent(self.config, self.server_manager)
        run_config = self.config.agent.run_config
        item = json.loads(kwargs["agent_item"])
        # Sampling follows verl's rollout config (which already holds the validation overrides); the per-turn
        # token limit is the agent's.
        generation = dict(plain(run_config.generation_config) or {})
        for key in ("temperature", "top_p", "top_k"):
            if sampling_params.get(key) is not None:
                generation[key] = sampling_params[key]
        started = time.time()
        result = await agent.run(
            [item],
            max_turns=run_config.max_turns,
            group_size=1,
            rollout=run_config.get("rollout", "chain"),
            rollout_config=plain(run_config.get("rollout_config")) or None,
            generation_config=generation,
            max_concurrent_episodes=1,
            context_config=plain(run_config.get("context_config")),
            use_token_ids=run_config.get("use_token_ids", True),
        )
        trajectory = result.trajectories[0]
        versions = agent.llm_engine.versions(str(trajectory.episode_id))
        sampled = agent.llm_engine.sampled(str(trajectory.episode_id))
        timing = {"generate_sequences": time.time() - started}
        # Every finished episode leaves its record, whatever becomes of its group (.records).
        send_episode(trajectory, kwargs.get("uid"), {"session": kwargs.get("session_id"), "sent_at_step": kwargs.get("global_steps"), "versions": versions})
        if lost(trajectory):
            await asyncio.to_thread(self.save, trajectory, kwargs)
            logger.warning("episode %s was lost to the platform; it is left out of its group", trajectory.episode_id)
            return []
        # Off the event loop: this tokenizes the whole episode, and every episode of the worker shares the loop.
        await asyncio.to_thread(self.save, trajectory, kwargs)
        # With subagents on a frozen endpoint (backend_config.frozen_endpoint) only the main agent's session is trained.
        main_only = bool(getattr(agent.llm_engine, "frozen_endpoint", None))
        return await asyncio.to_thread(episode_outputs, agent, result, versions=versions, timing=timing, sampled=sampled, main_only=main_only)

    def save(self, trajectory, kwargs: Dict[str, Any]) -> None:
        """Write the episode's trajectory when ``agent.run_config.save_trajectories_dir`` is set."""
        directory = self.config.agent.run_config.get("save_trajectories_dir")
        if not directory:
            return
        try:
            step = kwargs.get("global_steps", 0)
            folder = os.path.join(str(directory), f"step_{int(step)}")
            os.makedirs(folder, exist_ok=True)
            name = f"{kwargs.get('uid', 'episode')}_{kwargs.get('session_id', 0)}.json"
            with open(os.path.join(folder, name), "w", encoding="utf-8") as f:
                json.dump(trajectory.model_dump(mode="json"), f)
        except Exception:  # noqa: BLE001 -- a failed write must not cost the episode
            logger.exception("could not save the trajectory of episode %s", trajectory.episode_id)
