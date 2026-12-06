"""The episodes of a service: each one an ``agent.run`` paused at its environment calls."""

import asyncio
import json
import os
import time
import traceback
from typing import Any, Callable, Dict, List, Optional

from ..agents.utils.action_format import message_text
from .channel import METADATA_KEY, ExternalEnvironment, Outgoing

# What ends the harness's loop when the service has nothing else to say (mini-swe's finish command).
DEFAULT_FINISH_CALL = {"name": "bash", "arguments": {"command": "echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT"}}


def request_observations(messages: List[Dict[str, Any]]) -> Dict[str, str]:
    """The observations a request carries: its tool messages after the last assistant message, by call id."""
    observations: Dict[str, str] = {}
    for message in reversed(messages or []):
        role = message.get("role")
        if role == "assistant":
            break
        if role == "tool" and message.get("tool_call_id"):
            observations.setdefault(str(message["tool_call_id"]), message_text(message))
    return observations


class Episode:
    """One episode: the running ``agent.run``, its channel, and the last response given to the harness."""

    def __init__(self, service: "EpisodeService", key: str, item: Dict[str, Any]):
        self.service, self.key = service, key
        self.channel = ExternalEnvironment(key, service.rewrite_call, service.rewrite_observation)
        self.result = None
        self.error: Optional[str] = None
        self.last: Optional[Dict[str, Any]] = None  # the response the harness has (or is being sent)
        self.awaiting: set = set()  # its calls whose observations have not come back
        self.turn = 0
        self.lock = asyncio.Lock()
        self.touched = time.monotonic()  # the harness's last request
        self.finished_at: Optional[float] = None  # when the final response was made
        self.task = asyncio.ensure_future(self.run({**item, METADATA_KEY: key}))

    async def run(self, item: Dict[str, Any]) -> None:
        try:
            self.result = await self.service.agent.run([item], **self.service.run_kwargs)
        except asyncio.CancelledError:
            raise
        except Exception as e:  # noqa: BLE001 -- reported to the harness as the episode's end
            self.error = f"{type(e).__name__}: {e}"
            traceback.print_exc()
            return
        if self.service.on_episode_end is not None:
            try:
                self.service.on_episode_end(self)
            except Exception:  # noqa: BLE001 -- metrics must not turn a finished episode into a failed one
                traceback.print_exc()

    async def next(self, observations: Dict[str, str]) -> Dict[str, Any]:
        """The next response. A request that does not answer the last response's calls gets that response again
        (a retry), and so does any request after the final response."""
        self.touched = time.monotonic()
        async with self.lock:
            if self.awaiting:
                if not self.awaiting <= observations.keys():
                    return self.last
                self.trace({"observations": {call: observations[call][:2000] for call in self.awaiting}})
                self.channel.deliver({call: observations[call] for call in self.awaiting})
                self.awaiting = set()
            elif self.last is not None:
                return self.last
            outgoing = await self.next_outgoing()
            self.last = self.response(outgoing)
            return self.last

    async def next_outgoing(self) -> Outgoing:
        get = asyncio.ensure_future(self.channel.outbox.get())
        await asyncio.wait({get, self.task}, return_when=asyncio.FIRST_COMPLETED)
        if get.done():
            return get.result()
        get.cancel()
        if not self.channel.outbox.empty():
            return self.channel.outbox.get_nowait()
        # The episode is over (submitted, out of turns or context, or an error): the harness gets its finish call.
        return Outgoing(message=None, calls=[], final=True, finish_reason=self.finish_reason(), error=self.error)

    def trace(self, record: Dict[str, Any]) -> None:
        """Append ``record`` to the episode's trace file (``AGENTFLY_SERVE_TRACE_DIR``; off when unset): what went
        out to the harness and what came back, for debugging an episode after the fact."""
        directory = os.environ.get("AGENTFLY_SERVE_TRACE_DIR")
        if directory:
            os.makedirs(directory, exist_ok=True)
            with open(os.path.join(directory, f"{self.key}.jsonl"), "a") as f:
                f.write(json.dumps({"time": round(time.time(), 1), **record}) + "\n")

    def finish_reason(self) -> Optional[str]:
        trajectories = getattr(self.result, "trajectories", None) or []
        return str(trajectories[0].finish_reason) if trajectories else None

    def response(self, outgoing: Outgoing) -> Dict[str, Any]:
        """``outgoing`` as an OpenAI chat completion: the whole assistant response, with the calls to run."""
        self.turn += 1
        calls = list(outgoing.calls)
        if outgoing.final:
            calls.append({**self.service.finish_call, "id": f"call_finish_{self.turn}"})
        self.awaiting = set() if outgoing.final else {call["id"] for call in calls}
        if outgoing.final:
            self.finished_at = time.monotonic()
        self.trace({"turn": self.turn, "session": outgoing.session_id, "final": outgoing.final,
                    "finish_reason": outgoing.finish_reason, "error": outgoing.error, "calls": calls})
        source = outgoing.message or {}
        message: Dict[str, Any] = {
            "role": "assistant",
            "content": message_text(source) if source else "",
            "tool_calls": [
                {"id": call["id"], "type": "function",
                 "function": {"name": call["name"], "arguments": json.dumps(call["arguments"])}}
                for call in calls
            ],
        }
        reasoning = source.get("reasoning_content") or source.get("reasoning")
        if reasoning:
            message["reasoning_content"] = reasoning
        return {
            "id": f"chatcmpl-{self.key}-{self.turn}",
            "object": "chat.completion",
            "created": int(time.time()),
            "model": self.service.model,
            "choices": [{"index": 0, "message": message, "finish_reason": "tool_calls"}],
            "usage": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
            "agentfly": {"episode_id": self.key, "turn": self.turn, "session_id": outgoing.session_id,
                         "final": outgoing.final, "finish_reason": outgoing.finish_reason, "error": outgoing.error},
        }

    async def rows(self) -> List[Dict[str, Any]]:
        from .rows import episode_rows

        await asyncio.wait({self.task})
        if self.result is None:
            raise RuntimeError(f"episode {self.key} has no result ({self.error or 'cancelled'})")
        # Off the event loop: building a long episode's arrays would stall every other episode of this process.
        return await asyncio.to_thread(episode_rows, self.service.agent, self.result)

    def close(self) -> None:
        self.task.cancel()
        self.channel.close()
        # A backend that keeps records per session must not keep those of a dropped episode.
        drop = getattr(self.service.agent.llm_engine, "drop_sessions", None)
        if drop is not None and self.channel.episode_id:
            drop(f"{self.channel.episode_id}:")


class EpisodeService:
    """Episodes by id for one agent.

    ``run_kwargs`` are ``agent.run``'s (``max_turns``, ``rollout_config``, ``generation_config``, ...).
    ``make_item(request)`` turns an episode's first request (the chat-completions body) into the agent's input.
    ``finish_call`` is the tool call that ends the harness's loop; it is the last response of every episode.
    ``rewrite_call`` / ``rewrite_observation``: see :class:`ExternalEnvironment`.

    A harness can vanish without a word (its trajectory cancelled, its process killed), so episodes are also
    released by age: ``finished_ttl`` seconds after the final response if nobody fetched the rows, and
    ``idle_ttl`` seconds after the harness's last request.

    ``on_episode_end(episode)`` is called when an episode's run has ended with a result (before the harness
    fetches the rows): where a deployment sends the episode's record on (:mod:`.actors`).
    """

    def __init__(
        self,
        agent,
        run_kwargs: Dict[str, Any],
        make_item: Callable[[Dict[str, Any]], Dict[str, Any]],
        *,
        finish_call: Optional[Dict[str, Any]] = None,
        model: str = "agentfly",
        rewrite_call: Optional[Callable] = None,
        rewrite_observation: Optional[Callable] = None,
        finished_ttl: float = 1800.0,
        idle_ttl: float = 7200.0,
        on_episode_end: Optional[Callable[["Episode"], None]] = None,
    ):
        self.on_episode_end = on_episode_end
        self.finished_ttl, self.idle_ttl = float(finished_ttl), float(idle_ttl)
        self.rewrite_call, self.rewrite_observation = rewrite_call, rewrite_observation
        self.agent, self.make_item, self.model = agent, make_item, model
        self.run_kwargs = {"group_size": 1, "show_progress": False, **run_kwargs}
        self.finish_call = dict(finish_call or DEFAULT_FINISH_CALL)
        self.episodes: Dict[str, Episode] = {}

    def release_abandoned(self) -> List[str]:
        """Release the episodes nobody will come back for (see the class docstring); their keys."""
        now = time.monotonic()
        gone = [
            key for key, episode in self.episodes.items()
            if (episode.finished_at is not None and now - episode.finished_at > self.finished_ttl)
            or now - episode.touched > self.idle_ttl
        ]
        for key in gone:
            self.release(key)
        return gone

    async def next_response(self, key: str, request: Dict[str, Any]) -> Dict[str, Any]:
        self.release_abandoned()
        episode = self.episodes.get(key)
        if episode is None:
            episode = self.episodes[key] = Episode(self, key, self.make_item(request))
        return await episode.next(request_observations(request.get("messages") or []))

    async def rows(self, key: str) -> List[Dict[str, Any]]:
        """The episode's training rows; the episode is released."""
        episode = self.episodes[key]
        episode.touched = time.monotonic()
        try:
            return await episode.rows()
        finally:
            self.release(key)

    def release(self, key: str) -> bool:
        episode = self.episodes.pop(key, None)
        if episode is not None:
            episode.close()
        return episode is not None
