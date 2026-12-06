"""AgentFly behind RL360's training stack (``agent360.harbor.miles`` on miles and SGLang).

Here the framework does not run AgentFly's episodes inside its own loop. Its harness keeps the sandbox and calls
AgentFly's rollout service (:mod:`agentfly.serve`) for each response, so the service stays a separate piece that
knows nothing of RL360. This hook holds the two things that are specific to that stack:

- :mod:`.backend`: :class:`~.backend.TitoBackend` (``backend_config={"backend": "tito"}``), which generates on
  RL360's SGLang engines through the team's own client and records per token what its trainer needs.
- :mod:`.rows`: the episode's rows in RL360's ``Sample`` layout, from those records.

The harness side (calling the service, turning rows into samples) lives in RL360's repository
(``agent360/harbor/miles/agentfly_endpoint.py``).
"""
