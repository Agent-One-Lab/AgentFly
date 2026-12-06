"""AgentFly on verl's V1 trainer (``agentfly.verl.trainer.ppo.v1``).

verl starts one agent-loop task per episode. :class:`~.agent_loop.AgentFlyAgentLoop` runs that episode with an
AgentFly agent whose model calls go through verl's LLM client (:class:`~.backend.VerlClientBackend`), and returns
one row per agent segment (:mod:`.rows`). Select it in the training config::

    data.custom_cls.path=pkg://agentfly.hooks.verl.dataset  data.custom_cls.name=AgentFlyDataset
    actor_rollout_ref.rollout.agent.default_agent_loop=agentfly
    actor_rollout_ref.rollout.agent.agent_loop_config_path=<this directory>/agent_loops.yaml
    actor_rollout_ref.rollout.agent.agent_loop_manager_class=agentfly.hooks.verl.manager.AgentFlyAgentLoopManager

The agent comes from the config's ``agent`` section (``init_config`` and ``run_config``), as before. One group is
``actor_rollout_ref.rollout.n`` episodes of one prompt.
"""
