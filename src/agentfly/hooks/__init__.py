"""Hooks that connect AgentFly to training frameworks: one subpackage per framework.

A hook has four jobs: start an episode when the framework asks for one, send the agent's model calls to the
framework's engines, hand the episode back as rows in the framework's format, and let the framework's trainer
call AgentFly's estimators (:mod:`agentfly.algorithms`). The agent itself does not change.

- :mod:`agentfly.hooks.verl`: verl's V1 trainer (sync, colocate_async, separate_async).
- :mod:`agentfly.hooks.rl360`: RL360's stack, which calls the rollout service (:mod:`agentfly.serve`) from its own
  harness; the hook supplies the backend for its engines and its row layout.
"""
