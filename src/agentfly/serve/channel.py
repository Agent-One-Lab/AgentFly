"""The link between one episode and the harness that owns its environment."""

import asyncio
import json
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional

from ..core import Context
from ..tools.types import ToolResult

# The key in an episode's metadata that names its channel (set by the service on the episode's input).
METADATA_KEY = "external_environment"
NOT_RUN_MESSAGE = "Error: the environment returned no result for this call."
_CHANNELS: Dict[str, "ExternalEnvironment"] = {}


def external_environment(context: Context) -> Optional["ExternalEnvironment"]:
    """The episode's channel, or None when the episode owns its environment (training, local runs)."""
    key = (getattr(context, "metadata", None) or {}).get(METADATA_KEY)
    return _CHANNELS.get(key) if key else None


def call_arguments(tool_call: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    arguments = (tool_call.get("function") or {}).get("arguments")
    if isinstance(arguments, str):
        try:
            arguments = json.loads(arguments)
        except ValueError:
            return None
    return arguments if isinstance(arguments, dict) else None


def is_environment_call(tools: Dict[str, Any], tool_call: Dict[str, Any]) -> bool:
    """Whether ``tool_call`` acts on the environment: its tool's ``environment`` flag (see ``@tool``)."""
    flag = getattr(tools.get((tool_call.get("function") or {}).get("name")), "environment", False)
    if not callable(flag):
        return bool(flag)
    arguments = call_arguments(tool_call)
    try:
        return arguments is not None and bool(flag(**arguments))
    except TypeError:
        return False  # arguments the tool does not take: a malformed call, answered here


@dataclass
class Outgoing:
    """One response for the harness: the assistant message and those of its calls the harness is to run
    (``{"id", "name", "arguments"}``). ``final``: the episode is over; the service adds the harness's finish
    call and expects no observation."""

    message: Optional[Dict[str, Any]]
    calls: List[Dict[str, Any]]
    session_id: int = 0
    final: bool = False
    finish_reason: Optional[str] = None  # how the main agent's run ended
    error: Optional[str] = None  # the episode failed (no rows): the harness should treat it as an infrastructure failure


class ExternalEnvironment:
    """An episode's side and a service's side of the exchange.

    The agent's tool-call entry asks :meth:`tool_result` for every call. For the first environment call of a
    response the whole response goes out and the episode waits; the harness's observations for all of the
    response's calls come back together, so its other calls are answered without another exchange.

    ``rewrite_call(call, context)`` and ``rewrite_observation(text, context)`` let a service adapt calls and
    observations to its harness (identity when None).
    """

    def __init__(self, key: str, rewrite_call: Optional[Callable] = None, rewrite_observation: Optional[Callable] = None):
        self.key = key
        self.rewrite_call, self.rewrite_observation = rewrite_call, rewrite_observation
        self.outbox: asyncio.Queue = asyncio.Queue()
        self.episode_id: Optional[str] = None  # the episode's id in the rollout, once a tool call has shown it
        self._turn: Optional[int] = None  # the response now out, by identity
        self._observations: Dict[str, str] = {}
        self._reply: Optional[asyncio.Future] = None
        _CHANNELS[key] = self

    def close(self) -> None:
        _CHANNELS.pop(self.key, None)
        if self._reply is not None and not self._reply.done():
            self._reply.cancel()

    # -- the episode's side --
    async def tool_result(self, agent, context: Context, tool_call: Dict[str, Any]) -> Optional[ToolResult]:
        """The harness's result for ``tool_call``, or None when the call is not an environment call (it is then
        executed here as usual)."""
        self.episode_id = context.rollout_id
        message = getattr(context, "current_turn", None)
        tools = {tool.name: tool for tool in agent.tools}
        if message is None or not is_environment_call(tools, tool_call):
            return None
        if self._turn != id(message):
            calls = [
                {"id": call["id"], "name": call["function"]["name"], "arguments": call_arguments(call)}
                for call in message.get("tool_calls") or []
                if is_environment_call(tools, call)
            ]
            if self.rewrite_call is not None:
                calls = [self.rewrite_call(call, context) for call in calls]
            self._turn = id(message)
            self._reply = asyncio.get_running_loop().create_future()
            await self.outbox.put(Outgoing(message=message, calls=calls, session_id=context.running[-1]))
            self._observations = await self._reply
        observation = self._observations.get(tool_call["id"], NOT_RUN_MESSAGE)
        if self.rewrite_observation is not None:
            observation = self.rewrite_observation(observation, context)
        return ToolResult(
            name=tool_call["function"]["name"],
            arguments=call_arguments(tool_call) or {},
            observation=observation,
            status="success",
        )

    # -- the service's side --
    def deliver(self, observations: Dict[str, str]) -> None:
        if self._reply is not None and not self._reply.done():
            self._reply.set_result(dict(observations))
