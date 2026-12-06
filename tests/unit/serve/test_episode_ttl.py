"""An episode nobody comes back for is released by age (EpisodeService.release_abandoned)."""

import asyncio
from types import SimpleNamespace

from agentfly.serve.episodes import EpisodeService


class StubAgent:
    """An agent whose run ends at once (as a main agent that submits on its first turn)."""

    llm_engine = SimpleNamespace()

    async def run(self, items, **kwargs):
        return SimpleNamespace(trajectories=[SimpleNamespace(finish_reason="tool_control_end")])


def service(**ttl) -> EpisodeService:
    return EpisodeService(StubAgent(), {"max_turns": 1}, lambda request: {"messages": request["messages"]}, **ttl)


def test_finished_episode_released_after_ttl():
    async def scenario():
        s = service(finished_ttl=0.05)
        reply = await s.next_response("a", {"messages": [{"role": "user", "content": "x"}]})
        assert reply["agentfly"]["final"] and "a" in s.episodes
        assert s.release_abandoned() == []  # still within the ttl
        await asyncio.sleep(0.1)
        assert s.release_abandoned() == ["a"] and not s.episodes
    asyncio.run(scenario())


def test_fetched_rows_release_at_once_and_fresh_episode_stays():
    async def scenario():
        s = service(finished_ttl=60, idle_ttl=60)
        await s.next_response("a", {"messages": [{"role": "user", "content": "x"}]})
        assert s.release_abandoned() == [] and "a" in s.episodes
        assert s.release("a") and not s.episodes
    asyncio.run(scenario())


def test_idle_episode_released():
    async def scenario():
        s = service(finished_ttl=60, idle_ttl=0.05)
        await s.next_response("a", {"messages": [{"role": "user", "content": "x"}]})
        await asyncio.sleep(0.1)
        assert s.release_abandoned() == ["a"]
    asyncio.run(scenario())
