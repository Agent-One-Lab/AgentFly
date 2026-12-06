"""The weight version an episode of the service ended under (agentfly.serve.metrics)."""

from agentfly.agents.types import Trajectory
from agentfly.serve.metrics import episode_version


class Buffer:
    def __init__(self, versions):
        self.response_versions = versions


class Record:
    def __init__(self, versions):
        self.buffer = Buffer(versions)


class Result:
    def __init__(self, *episode_ids):
        self.trajectories = [Trajectory(segments=[], episode_id=e) for e in episode_ids]


class Versioned:
    """A backend that reports versions, as the service expects it (``episode_version(episode_id)``)."""

    def __init__(self, versions):
        self.versions = versions

    def episode_version(self, episode_id):
        return self.versions.get(episode_id)


def test_episode_version_asks_the_backend():
    backend = Versioned({"ep1": 3, "ep2": 7, "unversioned": None})
    assert episode_version(backend, Result("ep1")) == 3
    assert episode_version(backend, Result("ep1", "ep2")) == 7
    assert episode_version(backend, Result("unversioned")) == 0
    assert episode_version(backend, Result("unknown")) == 0
    assert episode_version(object(), Result("ep1")) == 0  # a backend that keeps no versions


def test_rl360_backend_reads_the_version_without_taking_the_records():
    from agentfly.hooks.rl360.backend import UNVERSIONED, TitoBackend

    class Sessions:  # what the method reads of a TitoBackend
        sessions = {
            "ep1:0": Record([2, 2, UNVERSIONED, 3, UNVERSIONED]),  # prompts and tool outputs carry no version
            "ep1:1": Record([2, 2, 2]),
            "ep2:0": Record([7]),
            "ep3:0": Record([UNVERSIONED]),
        }

    backend = Sessions()
    assert TitoBackend.episode_version(backend, "ep1") == 3
    assert TitoBackend.episode_version(backend, "ep2") == 7
    assert TitoBackend.episode_version(backend, "ep3") is None
    assert TitoBackend.episode_version(backend, "none") is None
    assert set(backend.sessions) == {"ep1:0", "ep1:1", "ep2:0", "ep3:0"}  # the rows still find their records
