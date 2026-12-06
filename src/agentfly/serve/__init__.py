"""AgentFly as an endpoint: an outside harness owns the environment, AgentFly owns the agents.

To the harness the service looks like a model. It asks for the next response (an OpenAI chat-completions request
carrying the observations of the last response's tool calls) and gets one assistant response whose tool calls it
runs in its own environment. Between two such responses AgentFly runs everything that needs no environment: the
main agent's turns, starting subagents, their turns, their reports. So the harness sees one stream of
environment calls, while the episode inside may be a whole system of agents.

Because the harness sees only that stream, it cannot rebuild what to train on. When the episode is over it asks
for the episode's training rows: one per agent session (the main agent and every subagent), as the trainer's
conversion makes them.

Which calls go out is the tools' own statement: ``@tool(environment=True)`` marks a tool that acts on the
environment. With a harness attached, such a call is never executed here.

- :mod:`.channel`: the link between an episode and the harness (:class:`ExternalEnvironment`).
- :mod:`.episodes`: the episodes of a service (:class:`EpisodeService`).
- :mod:`.rows`: an episode's training rows and their binary form.
- :mod:`.app`: the HTTP interface. ``python -m agentfly.serve --factory pkg.mod:function`` starts it.
- :mod:`.actors`: the same service as Ray actors (one per node, created on first use), for a harness in a Ray
  cluster.
- :mod:`.metrics`: the weight version an episode ended under. The episodes' records go to the hooks' record
  store (:mod:`agentfly.hooks.records`); the trainer publishes ``agent/rollout/*`` from there.
"""

from .channel import ExternalEnvironment, external_environment

__all__ = ["ExternalEnvironment", "external_environment"]  # the service: agentfly.serve.episodes.EpisodeService
