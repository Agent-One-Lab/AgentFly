"""What the episode service knows about a finished episode beyond its trajectory: the weight version it ended under.

The service does not publish metrics. Each finished episode's record goes to the hooks' record store
(:mod:`agentfly.hooks.records`), keyed by the episode; whoever trains on the episodes grades them, tells the store
the outcome and takes the records at each training step, into its own metrics (for RL360:
:mod:`agentfly.hooks.rl360.records`).
"""

from typing import Optional  # noqa: F401 -- kept for callers that annotate with it


def episode_version(backend, result) -> int:
    """The weight version the episode finished under, as its backend reports it (``backend.episode_version(id)``);
    0 when the backend keeps no versions."""
    report = getattr(backend, "episode_version", None)
    if report is None:
        return 0
    versions = [report(str(t.episode_id)) for t in getattr(result, "trajectories", None) or []]
    return max([int(v) for v in versions if v is not None], default=0)
