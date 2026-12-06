"""Chain rollout: one growing conversation per trajectory.

:class:`ChainRollout` runs many chains concurrently. Each turn generates a response, parses
and executes its tool calls, and appends the results to the same conversation, so the model is
trained on all of its turns in one sequence. Loop control (when a chain continues, ends or
raises) follows the rollout's run policy.
"""

import logging
import math
import os
import sys
import time
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

from agentfly.tools.src.context.tools import fold_messages_with_summarize

from ....core import Context
from ....tools.types import CONTROL_CONTINUE, CONTROL_END, CONTROL_RAISE
from ....utils.vision import image_to_data_uri
from ...types import Segment
from ...utils.action_format import message_text
from ...utils.messages import Messages
from ..base import Rollout
from ..events import FinishReason, MessageProduced, ToolObserved
from ..loop.generation import generate_response, prepare_generation_config
from ..loop.tokens import estimate_chat_prompt_tokens, observation_token_length
from ..sessions import LoopState, SessionResult
from ..structures import Chain, Step

# Extra tokens charged per tool observation for the chat-template prefix that wraps it
# (e.g. ``<|im_start|>user<tool_response>`` ... ``</tool_response><|im_end|>``). Approximate;
# used only for the max_model_len budget check, not for the actual prompt rendering.
TOOL_OBS_PREFIX_TOKENS = 15
# Headroom reserved below max_model_len for the context guard. The incremental
# per-turn token estimate has a small residual drift (a few tokens: single-render
# wrapper markers + generation suffix vs the flat TOOL_OBS_PREFIX_TOKENS), which
# at the exact ceiling can let an over-length prompt slip to vLLM — which RAISES
# and kills the whole run. Clipping the guard this far below max_model_len absorbs
# that drift. Env-overridable.
TOKEN_SAFETY_MARGIN = int(os.environ.get("AGENTFLY_TOKEN_SAFETY_MARGIN", "512"))

# What a chain does when its prompt reaches max_model_len - TOKEN_SAFETY_MARGIN.
CONTEXT_OVERFLOW_END = "end"  # the episode ends (FinishReason.MAX_MODEL_LEN)
CONTEXT_OVERFLOW_DROP_OLDEST = "drop_oldest"  # the oldest turns are dropped and the chain goes on
# The agent works within max_model_len - final_turn_reserve; on reaching it, it gets one last turn (a fixed user
# message, then one reply in the reserve) and the run ends after it.
CONTEXT_OVERFLOW_FINAL_TURN = "final_turn"
CONTEXT_OVERFLOW_MODES = (CONTEXT_OVERFLOW_END, CONTEXT_OVERFLOW_DROP_OLDEST, CONTEXT_OVERFLOW_FINAL_TURN)
# Under "final_turn", a tool result that would cut into the reserve is replaced by this note.
FINAL_TURN_OMITTED = "(This result is not shown: it does not fit in your remaining context.)"

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class ToolLoopResult:
    """Internal control value yielded by :meth:`Rollout.execute_turn_tools` as its
    last item — summarizes the tool-call loop's outcome for the strategy's turn loop.
    Not a ``RolloutEvent``.

    ``last_step`` is the final ``Action Input`` step (None if no valid tool ran).
    ``terminated`` is True when the loop stopped early on ``max_model_len`` (finish_reason
    is already set); the caller then ends the chain on ``last_step``.
    """

    last_step: Optional[Step]
    num_tool_calls: int
    have_set_resources: bool
    terminated: bool


# ---- mini-swe-agent format-error nudges (``config/mini.yaml`` ``format_error_template``,
# mini-swe-agent 2.4.6, rendered for the "no tool calls" case). The same text appears in
# the miniswe SFT trajectories, so it is on-distribution for models trained on them. ----
NO_TOOL_CALL_MESSAGE_MINISWE = "miniswe"
MINISWE_NO_TOOL_CALL_TEXT = (
    "Tool call error:\n\n<error>\nNo tool calls found in the response. Every response "
    "MUST include at least one tool call.\n</error>\n\nHere is general guidance on how "
    "to submit correct toolcalls:\n\nEvery response needs to use the 'bash' tool at "
    "least once to execute commands.\n\nCall the bash tool with your command as the "
    'argument:\n- Tool: bash\n- Arguments: {"command": "your_command_here"}\n\nIf '
    "you want to end the task, please issue the following command: `echo "
    "COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT`\nwithout any other command."
)
MINISWE_NO_TOOL_CALL_TRUNCATED_TEXT = (
    "Your previous response reached the output token limit (finish_reason=length) "
    "before you produced a tool call, so it was cut off. Respond more concisely and "
    "finish with exactly one bash tool call. If you need to think more, do so briefly."
)


@dataclass(frozen=True)
class TurnResult:
    """Internal control value yielded by :meth:`ChainRollout.run_turn` as its last
    item — carries the loop-control outcome that the old method returned. Not a
    ``RolloutEvent``; :meth:`ChainRollout.run_loop` consumes it and does not relay it."""

    next_step: Step
    have_set_resources: bool
    should_continue: bool


@dataclass(kw_only=True)
class ChainState(LoopState):
    """The turn loop's state for one conversation; :meth:`ChainRollout.run_loop` updates it.

    ``chain`` holds every step so far and ``current_step`` the one the model acts on
    next; ``info`` is the chain's info (the same dict). ``depth`` is kept across calls,
    so a conversation can be continued by calling ``run_loop`` again on the same state.
    """

    chain: Chain
    current_step: Step


class ChainRollout(Rollout):
    """
    Chain-based rollout strategy (L3): one growing conversation per session. It
    implements the strategy contract on :class:`ChainState`; the shared machinery on
    :class:`Rollout` (L2) runs the episodes, and agent-specific behavior is reached
    through the ``agent`` argument (a :class:`~agentfly.agents.rollout.agent.RolloutAgent`).
    """

    name = "chain"

    def __init__(
        self,
        *,
        on_no_tool_call: str = CONTROL_END,
        on_invalid_tool_call: str = CONTROL_END,
        on_tool_error: str = CONTROL_CONTINUE,
        max_consecutive_no_tool_calls: int = 3,
        no_tool_call_message: Optional[str] = NO_TOOL_CALL_MESSAGE_MINISWE,
        project_actions: bool = False,
        on_context_overflow: str = CONTEXT_OVERFLOW_END,
        final_turn_message: Optional[str] = None,
        final_turn_reserve: int = 2048,
        final_turn_on_max_turns: bool = False,
        branch: bool = True,
        report_metrics: bool = True,
        max_episode_seconds: Optional[float] = None,
        stop_outliers_sd: Optional[float] = None,
        stop_outliers_after: float = 0.8,
    ):
        """See :meth:`Rollout.__init__` for the loop-control policy.

        ``on_context_overflow`` is what happens when the prompt reaches
        ``max_model_len - TOKEN_SAFETY_MARGIN``: ``"end"`` (default) ends the episode;
        ``"drop_oldest"`` drops the oldest turns and goes on (see :meth:`drop_oldest_turns`),
        as SERA's sliding window. Its views repeat turns, so its results are for evaluation.
        ``"final_turn"`` keeps ``final_turn_reserve`` tokens free: the agent works within
        ``max_model_len - TOKEN_SAFETY_MARGIN - final_turn_reserve``, and the first time its prompt
        reaches that, ``final_turn_message`` is added as a user message and the agent gets one more
        reply (its tool calls run as usual, so a finish tool still ends the run normally); the run
        then ends with ``MAX_MODEL_LEN``. A tool result that would cut into the reserve is replaced by
        a short note, and the next turn is then the final turn. ``final_turn_on_max_turns`` gives the same last turn when a run uses its
        ``max_turns`` (it then ends with ``MAX_TURNS``). One final turn per run (``run_loop`` call).

        Under ``on_no_tool_call="continue"`` the loop mirrors mini-swe-agent's format-error
        handling: a tool-less turn gets a corrective **user** message (the nudge) and the
        model is queried again; ``max_consecutive_no_tool_calls`` tool-less turns in a row
        end the chain (``0`` = unlimited), and any turn that carries a tool call resets
        the streak. ``no_tool_call_message`` selects the nudge text: ``"miniswe"``
        renders mini-swe-agent's own ``format_error_template`` (length-aware: a turn cut
        off at the per-turn token cap gets the "reached the output token limit" variant),
        any other string is used verbatim, and ``None`` continues silently (no nudge).
        """
        super().__init__(
            branch=branch,
            report_metrics=report_metrics,
            on_no_tool_call=on_no_tool_call,
            on_invalid_tool_call=on_invalid_tool_call,
            on_tool_error=on_tool_error,
        )
        try:
            max_consecutive_no_tool_calls = int(max_consecutive_no_tool_calls)
        except (TypeError, ValueError):
            raise ValueError(
                f"max_consecutive_no_tool_calls must be a non-negative int, got {max_consecutive_no_tool_calls!r}"
            )
        if max_consecutive_no_tool_calls < 0:
            raise ValueError(
                f"max_consecutive_no_tool_calls must be a non-negative int, got {max_consecutive_no_tool_calls!r}"
            )
        if no_tool_call_message is not None and not isinstance(no_tool_call_message, str):
            raise ValueError(f"no_tool_call_message must be a str or None, got {no_tool_call_message!r}")
        self.max_consecutive_no_tool_calls = max_consecutive_no_tool_calls
        self.no_tool_call_message = no_tool_call_message or None
        # Wall-clock limit of one episode, all its sessions together (None: no limit). A batch waits for its
        # slowest episode, so a few very long ones set the time of a whole training step. Past the limit no agent
        # of the episode takes another turn (``FinishReason.TIME_LIMIT``); the reward still grades what was done.
        if max_episode_seconds is not None and float(max_episode_seconds) <= 0:
            raise ValueError(f"max_episode_seconds must be positive or None, got {max_episode_seconds!r}")
        self.max_episode_seconds = float(max_episode_seconds) if max_episode_seconds is not None else None
        # Stopping the slowest episodes of a batch by the batch's own times (None: off). Once the share
        # ``stop_outliers_after`` of the batch's episodes has finished, an episode running longer than the mean of
        # the finished ones plus ``stop_outliers_sd`` standard deviations takes no further turn
        # (``FinishReason.TIME_LIMIT``; the reward grades what it did). The limit follows the finished episodes
        # and is never below the longest of them. Times are of the agents' work, without the grading.
        if stop_outliers_sd is not None and float(stop_outliers_sd) < 0:
            raise ValueError(f"stop_outliers_sd must be non-negative or None, got {stop_outliers_sd!r}")
        if not 0 < float(stop_outliers_after) <= 1:
            raise ValueError(f"stop_outliers_after must be in (0, 1], got {stop_outliers_after!r}")
        self.stop_outliers_sd = float(stop_outliers_sd) if stop_outliers_sd is not None else None
        self.stop_outliers_after = float(stop_outliers_after)
        self.finished_episode_seconds: List[float] = []
        # verl-agent-faithful ALWAYS-STEP rollout (same semantics as StepRollout): a turn
        # with no extractable ``<action>`` steps the env with the last-30-chars garbage
        # fallback (format-invalid, penalized) instead of ending, and the episode ends
        # ONLY on env done or max_turns. Keeps the two rollouts' termination identical
        # so step-vs-chain comparisons don't confound rollout type with early exits.
        self.project_actions = project_actions
        if on_context_overflow not in CONTEXT_OVERFLOW_MODES:
            raise ValueError(f"on_context_overflow must be one of {CONTEXT_OVERFLOW_MODES}, got {on_context_overflow!r}")
        self.on_context_overflow = on_context_overflow
        if (on_context_overflow == CONTEXT_OVERFLOW_FINAL_TURN or final_turn_on_max_turns) and not (
            isinstance(final_turn_message, str) and final_turn_message.strip()
        ):
            raise ValueError("final_turn_message is required with on_context_overflow='final_turn' or final_turn_on_max_turns")
        if not isinstance(final_turn_reserve, int) or final_turn_reserve < 0:
            raise ValueError(f"final_turn_reserve must be a non-negative int, got {final_turn_reserve!r}")
        self.final_turn_message = final_turn_message
        self.final_turn_reserve = final_turn_reserve
        self.final_turn_on_max_turns = bool(final_turn_on_max_turns)

    # ---- the final turn (on_context_overflow="final_turn", final_turn_on_max_turns) ----

    def final_turn_mode(self) -> bool:
        return self.on_context_overflow == CONTEXT_OVERFLOW_FINAL_TURN

    def final_turn_open(self, chain: Chain) -> bool:
        """Whether the run's final turn is still available (not yet given)."""
        return "final_turn" not in chain.info

    def add_final_turn_step(self, agent, chain: Chain, step: Step, reason: str) -> Step:
        """A step holding ``step``'s messages plus the final-turn message; the next reply is the run's last."""
        messages = step.messages.copy()
        messages.append({"role": "user", "content": [{"type": "text", "text": self.final_turn_message}]})
        final_step = chain.add_step(type="Final Turn", messages=messages, description=self.final_turn_message)
        final_step.total_token_length = (
            step.total_token_length + observation_token_length(agent, self.final_turn_message) + TOOL_OBS_PREFIX_TOKENS
        )
        chain.info["final_turn"] = "pending"
        chain.info["final_turn_reason"] = reason
        chain.info["final_turns"] = chain.info.get("final_turns", 0) + 1
        return final_step

    # ---- the strategy contract ----

    def new_state(self, agent, messages: List[Dict], *, episode_id: str, info: Dict[str, Any]) -> ChainState:
        """A chain whose root step holds ``messages``; ``info`` becomes the chain's info."""
        chain = Chain(info)
        root = chain.add_step(type="Action Input", messages=messages)
        return ChainState(episode_id=episode_id, info=info, chain=chain, current_step=root)

    def transcript(self, state: ChainState) -> List[List[Dict]]:
        """The views context folding stored, then the current one."""
        return [*state.chain.histories, state.current_step.messages.messages]

    def segments(self, state: ChainState) -> List[Segment]:
        """One segment per view of :meth:`transcript` (several when context tools fold, or when
        old turns were dropped: the view after each drop repeats turns, ``repeats_turns``)."""
        dropped_after = set(state.chain.dropped_after)
        return [
            Segment(messages=messages, repeats_turns=(i - 1) in dropped_after)
            for i, messages in enumerate(self.transcript(state))
        ]

    def records(self, state: ChainState) -> List[Step]:
        """The chain's steps that carry a tool result."""
        return [step for step in state.chain.steps() if step.tool_result is not None]

    def result(self, state: ChainState) -> SessionResult:
        return self.session_result(
            state,
            finish_reason=state.info.get("finish_reason"),
            turns=sum(step.type == "Thought" for step in state.chain.steps()),
        )

    def pending_response(self, state: ChainState) -> Optional[str]:
        """The assistant text of the turn whose tools are running: the chain's last step is the Thought step
        holding the prompt plus that response (``run_turn`` adds it before executing tools)."""
        last = state.chain.steps()[-1]
        messages = last.messages.messages
        if last.type != "Thought" or not messages or messages[-1].get("role") != "assistant":
            return None
        return message_text(messages[-1])

    def set_forced_responses(self, state: ChainState, responses: List[str]) -> None:
        state.chain.forced_responses = list(responses)

    def add_message(self, agent, state: ChainState, message: Dict) -> None:
        """Continue the conversation with ``message``: a new step after the current one,
        holding its messages plus ``message``, becomes the step the model acts on next.
        The finish reason of the run that stopped is cleared.

        ``run_loop`` does not advance ``depth`` on the turn that ends a run (its step is
        terminal), so it is advanced here and the next turn gets a new number."""
        previous = state.current_step
        if previous.is_terminal:
            state.depth += 1
        step = state.chain.add_step(type="Action Input", messages=[*previous.messages.messages, message])
        step.total_token_length = (
            previous.total_token_length + observation_token_length(agent, message_text(message)) + TOOL_OBS_PREFIX_TOKENS
        )
        state.current_step = step
        state.info.pop("finish_reason", None)

    def episode_time_limit(self) -> Optional[float]:
        """Seconds an episode may run before it takes no further turn, or None: ``max_episode_seconds`` and,
        once enough of the batch has finished, the outlier limit from the finished episodes' times."""
        limit = self.max_episode_seconds
        times = self.finished_episode_seconds
        total = getattr(self, "episode_total", 0)
        if self.stop_outliers_sd is not None and total and len(times) >= max(2, math.ceil(self.stop_outliers_after * total)):
            mean = sum(times) / len(times)
            sd = (sum((t - mean) ** 2 for t in times) / len(times)) ** 0.5
            outlier = max(mean + self.stop_outliers_sd * sd, max(times))
            limit = outlier if limit is None else min(limit, outlier)
        return limit

    async def run_loop(
        self,
        *,
        agent,
        context: Context,
        state: ChainState,
        tools: List[Dict],
        max_turns: int,
        generation_config: Optional[Dict[str, Any]],
    ):
        """Run up to ``max_turns`` turns of ``agent`` on ``state``; yields
        ``MessageProduced`` / ``ToolObserved``.

        Only the turns: no context set-up, first-step hook, reward, resource release or
        metrics. ``state`` is updated in place (current step, depth, resources flag) and
        ``state.info["finish_reason"]`` is set when the loop stops (``max_turns`` unless
        a turn ended it). ``max_turns`` counts the turns of this call; calling again on
        the same state continues the same conversation.
        """
        turns = 0
        if getattr(context, "episode_started_at", None) is None:
            context.episode_started_at = time.monotonic()  # the main agent's first run; subagents' runs come later
        while not state.current_step.is_terminal:
            if getattr(context, "episode_ended", None):
                # A tool found the episode's environment gone (e.g. its sandbox was killed): no agent of the episode
                # can do anything more, so none takes another turn.
                state.current_step.is_terminal = True
                state.info["finish_reason"] = FinishReason.ENVIRONMENT_LOST
                break
            limit = self.episode_time_limit()
            if limit is not None and time.monotonic() - context.episode_started_at > limit:
                state.current_step.is_terminal = True
                state.info["finish_reason"] = FinishReason.TIME_LIMIT
                break
            if turns >= max_turns:
                if not (self.final_turn_on_max_turns and self.final_turn_open(state.chain)):
                    break
                state.current_step = self.add_final_turn_step(
                    agent, state.chain, state.current_step, FinishReason.MAX_TURNS
                )
            turn_result: Optional[TurnResult] = None
            async for item in self.run_turn(
                agent=agent,
                episode_id=state.episode_id,
                chain=state.chain,
                current_step=state.current_step,
                depth=state.depth,
                tools=tools,
                generation_config=generation_config,
                context=context,
                have_set_resources=state.have_set_resources,
            ):
                if isinstance(item, TurnResult):
                    turn_result = item
                else:
                    yield item  # RolloutEvent — relay to consumer
            state.have_set_resources = turn_result.have_set_resources
            state.current_step = turn_result.next_step
            if turn_result.should_continue and state.info.get("final_turn") == "taken":
                # the final turn's reply did not end the run: the run ends here
                state.current_step.is_terminal = True
                state.info["finish_reason"] = state.info["final_turn_reason"]
                break
            if not turn_result.should_continue:
                break
            state.depth += 1
            turns += 1

        if "finish_reason" not in state.info:
            state.info["finish_reason"] = FinishReason.MAX_TURNS
        # The no-tool-call streak and the final turn only count within a run; the rest of info
        # becomes the trajectory's metadata.
        state.info.pop("no_tool_call_streak", None)
        state.info.pop("final_turn", None)
        state.info.pop("final_turn_reason", None)
        state.info.pop("context_full", None)

    def generation_filled_budget(
        self, agent, new_msg: Dict[str, Any], current_step: Step, tools, generation_config
    ) -> bool:
        """True when the sampled response used its whole per-turn token budget.

        The training backend reports no per-turn stop reason, so a cut-off turn is
        inferred from the sampled ``token_ids`` reaching the effective ``max_tokens``
        that :func:`prepare_generation_config` resolved for this step. Unknown when
        either side is missing (then ``False``).
        """
        ids = new_msg.get("token_ids") if isinstance(new_msg, dict) else None
        if not ids:
            return False
        try:
            budget = prepare_generation_config(agent, generation_config, current_step, tools=tools).get(
                "max_tokens"
            )
            budget = int(budget) if budget is not None else None
        except Exception:  # noqa: BLE001 — diagnostics must never break the loop
            budget = None
        return budget is not None and len(ids) >= budget

    async def run_turn(
        self,
        *,
        agent,
        episode_id: str,
        chain: Chain,
        current_step: Step,
        depth: int,
        tools: List[Dict],
        generation_config: Dict[str, Any],
        context: Context,
        have_set_resources: bool,
    ):
        """
        Run one turn: generate response, add thought step, process tool calls.

        Async generator. Yields :mod:`.events` (``MessageProduced`` after generation,
        ``ToolObserved`` per tool result) and, as its **last** item, exactly one
        :class:`TurnResult` carrying ``(next_step, have_set_resources, should_continue)``
        — the control value the method used to return. :meth:`run_loop` relays the
        events and consumes the ``TurnResult``. When ``should_continue`` is False the
        chain loop breaks and ``next_step`` is the final step for this chain.

        The turn reads as a sequence of steps: context-length pre-check → generate →
        project actions → record/emit message → terminal check → run tool calls
        (:meth:`execute_turn_tools`) → decide outcome.
        """
        max_model_len = getattr(agent, "max_model_len", None)

        # --- SKILLRL_TOKEN_DEBUG: per-turn drift probe. The pre-check below trusts
        # the INCREMENTAL running estimate (running_total + obs_raw + TOOL_OBS_PREFIX
        # per turn). This probe re-tokenizes the real prompt EXACTLY (uncapped) and
        # logs incremental-vs-exact so we can catch the turn where the incremental
        # estimate under-counts what vLLM will actually tokenize (the 40968>40960
        # crash). Localized to the danger zone so the O(n) recompute cost is bounded;
        # off unless the env var is set. ---
        # Gate on DEPTH (not on the incremental estimate we're auditing) and use
        # print(flush) — agentfly's rollout logger is not captured in the job
        # stdout, but verl's step prints are, so print is what actually surfaces.
        if os.environ.get("SKILLRL_TOKEN_DEBUG") and max_model_len is not None:
            min_depth = int(os.environ.get("SKILLRL_TOKEN_DEBUG_MINDEPTH", "6"))
            if depth >= min_depth:
                incr = current_step.total_token_length
                try:
                    exact = estimate_chat_prompt_tokens(agent, current_step, tools=tools, cap=False)
                except Exception:  # noqa: BLE001
                    exact = -1
                margin = int(os.environ.get("SKILLRL_TOKEN_DEBUG_MARGIN", "6000"))
                # Only surface turns that matter: near/over the ceiling by EITHER
                # measure, or a large incremental-vs-exact divergence.
                if (
                    exact >= max_model_len - margin
                    or incr >= max_model_len - margin
                    or (exact >= 0 and abs(exact - incr) > 100)
                ):
                    logger.info(
                        f"[TOKDBG] episode={episode_id} depth={depth} incr={incr} "
                        f"exact={exact} drift={(exact - incr) if exact >= 0 else 'NA'} "
                        f"max={max_model_len} guard_fires={incr >= max_model_len} "
                        f"exact_over={(exact > max_model_len) if exact >= 0 else 'NA'} "
                        f"slips_through={exact >= 0 and exact > max_model_len and incr < max_model_len}"
                    )

        # 1. Pre-check: stop before generating if already at/over the context limit
        # (or, under on_context_overflow="drop_oldest", drop old turns to make room; under
        # "final_turn", give the run's last turn once the prompt reaches the working limit).
        if (
            self.final_turn_mode()
            and max_model_len is not None
            and self.final_turn_open(chain)
            and (
                current_step.total_token_length >= max_model_len - TOKEN_SAFETY_MARGIN - self.final_turn_reserve
                or chain.info.get("context_full")  # a tool result no longer fitted
            )
        ):
            current_step = self.add_final_turn_step(agent, chain, current_step, FinishReason.MAX_MODEL_LEN)
        if (
            max_model_len is not None
            and current_step.total_token_length >= max_model_len - TOKEN_SAFETY_MARGIN
            and not (
                self.on_context_overflow == CONTEXT_OVERFLOW_DROP_OLDEST
                and self.drop_oldest_turns(agent, chain, current_step, tools)
            )
        ):
            current_step.is_terminal = True
            chain.info["finish_reason"] = FinishReason.MAX_MODEL_LEN
            yield TurnResult(current_step, have_set_resources, False)
            return

        if chain.info.get("final_turn") == "pending":
            chain.info["final_turn"] = "taken"  # this reply is the run's last

        # 2. Generate the assistant message and record it as a thought step.
        # Agents may mutate current_step.messages (e.g. append a user nudge). Must run
        # before copying newest_messages so trajectories and tool folding see the same
        # history the LLM was given (generate_async reads current_step.messages).
        agent.maybe_append_context_trigger_user_message(current_step)
        newest_messages = current_step.messages.copy()
        try:
            new_msg, total_token_length = await generate_response(
                agent,
                chain=chain,
                current_step=current_step,
                tools=tools,
                depth=depth,
                episode_id=episode_id,
                generation_config=generation_config,
                context=context,
                use_token_ids=self.use_token_ids,
            )
        except Exception as e:  # noqa: BLE001
            # Backstop for an over-length prompt reaching vLLM: it RAISES
            # (ValueError "Prompt length ... exceeds the model's maximum context
            # length" / VLLMValidationError "max_tokens must be at least 1, got
            # 0"), and unhandled that kills the entire run. The TOKEN_SAFETY_MARGIN
            # guard should prevent ever getting here, but if a residual drift slips
            # through, abort THIS chain gracefully instead of propagating.
            error_text = str(e)
            if (
                "maximum context length" in error_text
                or "Prompt length" in error_text
                or "max_tokens must be at least 1" in error_text
            ):
                logger.warning(
                    f"[TOKDBG] OVER-LENGTH at generation (episode={episode_id} "
                    f"depth={depth}) — aborting chain, not raising. incr="
                    f"{current_step.total_token_length} max={max_model_len} :: {error_text[:180]}"
                )
                current_step.is_terminal = True
                chain.info["finish_reason"] = FinishReason.MAX_MODEL_LEN
                yield TurnResult(current_step, have_set_resources, False)
                return
            raise

        # Resolve projection before append()/copy() snapshot the message:
        # execute_turn_tools reads tool_calls from the recorded thought step.
        tool_calls = new_msg.get("tool_calls") or []
        if not tool_calls and self.project_actions:
            projected = self.projected_tool_call(agent, new_msg)
            if projected is not None:
                tool_calls = [projected]
                new_msg["tool_calls"] = tool_calls

        newest_messages.append(new_msg)
        thought_step = chain.add_step(
            type="Thought",
            messages=newest_messages.copy(),
            description=new_msg.get("content", ""),
        )
        thought_step.total_token_length = total_token_length if total_token_length is not None else 0
        yield MessageProduced(
            episode_id=episode_id,
            depth=depth,
            message=new_msg,
            total_token_length=total_token_length,
        )

        # Per-turn budget hit (mini-swe's finish_reason == "length"): counted for
        # every generation so the batch summary can report looping/runaway
        # thinking, and reused below to pick the length-aware nudge.
        filled_budget = self.generation_filled_budget(agent, new_msg, current_step, tools, generation_config)
        if filled_budget:
            chain.info["capped_turns"] = chain.info.get("capped_turns", 0) + 1

        # 3. Terminal / control checks on the generated message.
        if tool_calls:
            # A tool-carrying turn resets mini-swe's consecutive format-error streak.
            chain.info["no_tool_call_streak"] = 0
        ends_at_limit = self.on_context_overflow == CONTEXT_OVERFLOW_END or (
            self.final_turn_mode() and not self.final_turn_open(chain)
        )
        if (
            ends_at_limit
            and max_model_len is not None
            and thought_step.total_token_length >= max_model_len - TOKEN_SAFETY_MARGIN
        ):
            # Hard limit: context length exceeded (drop_oldest makes room before the next turn instead).
            thought_step.is_terminal = True
            chain.info["finish_reason"] = FinishReason.MAX_MODEL_LEN
        elif not tool_calls:
            # #1 no tool call at all → the run's on_no_tool_call policy.
            control = self.on_no_tool_call
            if control == CONTROL_RAISE:
                raise RuntimeError(
                    f"Model produced no tool call and on_no_tool_call='raise': {new_msg.get('content', '')!r}"
                )
            thought_step.is_terminal = control == CONTROL_END
            if thought_step.is_terminal:
                chain.info["finish_reason"] = FinishReason.NO_TOOL_CALLS
            else:
                # 'continue' (mini-swe-agent format-error semantics): count the
                # miss; the streak limit ends the chain like mini-swe's
                # RepeatedFormatError. Any tool-carrying turn resets the streak.
                streak = chain.info.get("no_tool_call_streak", 0) + 1
                chain.info["no_tool_call_streak"] = streak
                chain.info["no_tool_call_turns"] = chain.info.get("no_tool_call_turns", 0) + 1
                limit = self.max_consecutive_no_tool_calls
                if limit and streak >= limit:
                    thought_step.is_terminal = True
                    chain.info["finish_reason"] = FinishReason.REPEATED_NO_TOOL_CALLS
        elif not self.project_actions and self.message_ends_episode(new_msg):
            # The model explicitly ended (a sentinel / parser status) on a turn that
            # carried a tool call — end without executing it (existing behavior). Under
            # ``project_actions`` verl-agent has no such sentinel: it always steps and ends
            # only on env done / max_turns, so this early end is skipped (as in StepRollout).
            thought_step.is_terminal = True
            chain.info["finish_reason"] = FinishReason.TERMINAL

        if thought_step.is_terminal:
            yield TurnResult(thought_step, have_set_resources, False)
            return
        if not tool_calls:
            # on_no_tool_call == 'continue': nothing to execute. Append the nudge as
            # a user turn (mini-swe's format_error_template) so the next generation
            # is conditioned on it; it is a user message, so training masks it out
            # like any observation. Token accounting mirrors a tool observation.
            nudge = self.render_no_tool_call_message(truncated=filled_budget)
            if nudge is None:
                yield TurnResult(thought_step, have_set_resources, True)
                return
            chain.info["no_tool_call_nudges"] = chain.info.get("no_tool_call_nudges", 0) + 1
            nudge_msg = {"role": "user", "content": [{"type": "text", "text": nudge}]}
            nudge_step = chain.add_step(
                type="Format Error",
                messages=[*newest_messages, nudge_msg],
                description=nudge,
            )
            nudge_step.total_token_length = (
                thought_step.total_token_length + observation_token_length(agent, nudge) + TOOL_OBS_PREFIX_TOKENS
            )
            if (
                ends_at_limit
                and max_model_len is not None
                and nudge_step.total_token_length >= max_model_len - TOKEN_SAFETY_MARGIN
            ):
                nudge_step.is_terminal = True
                chain.info["finish_reason"] = FinishReason.MAX_MODEL_LEN
                yield TurnResult(nudge_step, have_set_resources, False)
                return
            yield TurnResult(nudge_step, have_set_resources, True)
            return

        # 4. Execute tool calls. execute_turn_tools yields ToolObserved per
        # call and, as its last item, a ToolLoopResult summarizing the loop.
        loop_result: Optional[ToolLoopResult] = None
        async for item in self.execute_turn_tools(
            agent,
            episode_id=episode_id,
            chain=chain,
            depth=depth,
            tools=tools,
            context=context,
            thought_step=thought_step,
            newest_messages=newest_messages,
            have_set_resources=have_set_resources,
        ):
            if isinstance(item, ToolLoopResult):
                loop_result = item
            else:
                yield item  # ToolObserved — relay
        have_set_resources = loop_result.have_set_resources

        # 5. Decide the turn outcome. (tool_calls was non-empty, so a step was produced.)
        if loop_result.terminated:  # context length hit mid tool loop (finish_reason set)
            yield TurnResult(loop_result.last_step, have_set_resources, False)
            return
        if loop_result.last_step is not None and loop_result.last_step.is_terminal:
            # A tool ended the episode (explicit control='end' or an error routed to 'end').
            chain.info["finish_reason"] = self.tool_finish_reason(loop_result.last_step.tool_result)
            yield TurnResult(loop_result.last_step, have_set_resources, False)
            return
        yield TurnResult(loop_result.last_step, have_set_resources, True)

    # ---- moved from Rollout: used only by the chain loop ----

    def render_no_tool_call_message(self, *, truncated: bool = False) -> Optional[str]:
        """The nudge text for a tool-less turn, or ``None`` when nudging is disabled.

        ``truncated`` marks a turn whose generation filled the per-turn token budget
        (mini-swe's ``finish_reason == "length"`` case), which selects the length-aware
        variant of the mini-swe template.
        """
        if self.no_tool_call_message is None:
            return None
        if self.no_tool_call_message != NO_TOOL_CALL_MESSAGE_MINISWE:
            return self.no_tool_call_message
        if truncated:
            return MINISWE_NO_TOOL_CALL_TRUNCATED_TEXT
        return MINISWE_NO_TOOL_CALL_TEXT

    async def execute_turn_tools(
        self,
        agent,
        *,
        episode_id: str,
        chain: Chain,
        depth: int,
        tools: List[Dict],
        context: Context,
        thought_step: Step,
        newest_messages: Messages,
        have_set_resources: bool,
    ):
        """Execute the assistant message's tool calls (supports multiple per turn).

        Async generator: yields a ``ToolObserved`` per executed call and, as its **last**
        item, exactly one :class:`ToolLoopResult`. Owns per-tool observation-step
        bookkeeping, token accounting, context folding, and the mid-loop ``max_model_len``
        termination.

        Each tool result is resolved to a loop control via :meth:`resolve_tool_control`
        (the tool's explicit ``control`` wins; else the ``status`` diagnosis routes to the
        run policy). A malformed call (``status="invalid"``) → ``on_invalid_tool_call``; a
        tool-body exception (``status="error"``) → ``on_tool_error``; a clean result
        continues. ``raise`` fails fast; ``end`` marks the step terminal and stops the loop.
        """
        max_model_len = getattr(agent, "max_model_len", None)
        num_tool_calls = 0
        action_input_step: Optional[Step] = None
        running_total_token_length = thought_step.total_token_length

        # A tool can see the response it was called from and its own call (e.g. to hand the whole response to an
        # external environment, :mod:`agentfly.serve`).
        context.current_turn = thought_step.messages[-1]
        for tool_call in thought_step.messages[-1].get("tool_calls") or []:
            context.current_tool_call = tool_call
            # A malformed call comes back as a ``status="invalid"`` result (submit_tool_call
            # no longer raises); ``resolve_tool_control`` below routes it via the run policy.
            result = await agent.execute_tool_call(
                context,
                tool_call,
                newest_messages,
                chain,
                episode_id,
                depth,
                have_set_resources,
            )
            num_tool_calls += 1
            have_set_resources = True

            # The per-turn tool result is carried on the Step it produced
            # (``action_input_step.tool_result``) — the single per-turn source for
            # metric-averaging (logging, in Rollout.finish_episode) and feature harvesting
            # (Trajectory.steps). One Step per tool call (== one turn for action agents).
            action_input_step = chain.add_step(
                type="Action Input",
                messages=newest_messages.copy(),
                description=result.arguments,
                tool_result=result,
            )
            observation = result.observation
            yield ToolObserved(
                episode_id=episode_id,
                depth=depth,
                tool_name=tool_call["function"]["name"],
                observation=observation,
                status=result.status,
                image=result.image,
            )
            obs_token_length = observation_token_length(agent, observation)
            action_input_step.total_token_length = (
                running_total_token_length + obs_token_length + TOOL_OBS_PREFIX_TOKENS
            )
            running_total_token_length = action_input_step.total_token_length

            if (
                self.final_turn_mode()
                and max_model_len is not None
                and self.final_turn_open(chain)
                and action_input_step.total_token_length
                > max_model_len - TOKEN_SAFETY_MARGIN - self.final_turn_reserve
            ):
                # The result would cut into the final turn's reserve: show a short note instead.
                running_total_token_length -= obs_token_length
                observation = FINAL_TURN_OMITTED
                obs_token_length = observation_token_length(agent, observation)
                running_total_token_length += obs_token_length
                action_input_step.total_token_length = running_total_token_length
                chain.info["omitted_results"] = chain.info.get("omitted_results", 0) + 1
                chain.info["context_full"] = True  # the next turn is the final turn

            # Terminate if context length exceeded after this tool observation
            if (
                (self.on_context_overflow == CONTEXT_OVERFLOW_END
                 or (self.final_turn_mode() and not self.final_turn_open(chain)))
                and max_model_len is not None
                and action_input_step.total_token_length >= max_model_len - TOKEN_SAFETY_MARGIN
            ):
                action_input_step.is_terminal = True
                chain.info["finish_reason"] = FinishReason.MAX_MODEL_LEN
                yield ToolLoopResult(action_input_step, num_tool_calls, have_set_resources, terminated=True)
                return

            new_content = [{"type": "text", "text": observation}]
            if result.image:
                image_base64 = image_to_data_uri(result.image)
                new_content.append({"type": "image", "image": image_base64})

            # Apply context folding based on the tool result (currently only summarize).
            updated_messages, did_fold_context = self.apply_context_folding(
                agent,
                chain=chain,
                messages=newest_messages,
                tool_name=tool_call["function"]["name"],
                observation=observation,
                tool_call_id=tool_call["id"],
                tool_result_name=result.name,
                new_content=new_content,
            )

            action_input_step.messages = updated_messages
            newest_messages = updated_messages.copy()
            if did_fold_context:
                # Folded history is shorter; re-measure prompt tokens for the new
                # messages (same path as first generation) instead of keeping the
                # pre-fold cumulative total.
                try:
                    folded_prompt_tokens = estimate_chat_prompt_tokens(agent, action_input_step, tools=tools)
                except ValueError:
                    folded_prompt_tokens = 0
                action_input_step.total_token_length = folded_prompt_tokens
                running_total_token_length = folded_prompt_tokens

            # Resolve this tool result to a loop control (tool's explicit ``control`` wins;
            # else ``status`` routes to the run policy). ``raise`` aborts; ``end`` marks the
            # step terminal and stops the tool loop; ``continue`` runs the next call / turn.
            control = self.resolve_tool_control(result)
            if control == CONTROL_RAISE:
                self.raise_for_result(result)
            action_input_step.is_terminal = control == CONTROL_END
            if action_input_step.is_terminal:
                break

        yield ToolLoopResult(action_input_step, num_tool_calls, have_set_resources, terminated=False)

    def drop_oldest_turns(self, agent, chain: Chain, step: Step, tools: List[Dict]) -> bool:
        """Make room in ``step``'s prompt by dropping its oldest turns, as SERA's sliding window.

        The leading system and user messages (the task) stay. Then whole turns (an assistant
        message and the messages after it) are dropped from the oldest until the prompt is
        below ``max_model_len - TOKEN_SAFETY_MARGIN``; the newest turn is always kept. The view
        before dropping is stored in ``chain.histories``, a segment of its own, as context
        folding does; the next view repeats turns of it (see :meth:`segments`). Returns False,
        changing nothing, when even the newest turn alone does not fit.
        """
        messages = list(step.messages.messages)
        head = 0
        while head < len(messages) and messages[head].get("role") in ("system", "user"):
            head += 1
        turns: List[List[Dict]] = []
        for message in messages[head:]:
            if message.get("role") == "assistant" or not turns:
                turns.append([message])
            else:
                turns[-1].append(message)
        limit = agent.max_model_len - TOKEN_SAFETY_MARGIN
        original = step.messages
        while len(turns) > 1:
            turns.pop(0)
            step.messages = Messages.from_turns(
                messages[:head] + [m for turn in turns for m in turn], **original.meta
            )
            tokens = estimate_chat_prompt_tokens(agent, step, tools=tools, cap=False)
            if tokens < limit:
                chain.histories.append(original.messages)
                chain.dropped_after.append(len(chain.histories) - 1)
                chain.info["context_drops"] = chain.info.get("context_drops", 0) + 1
                step.total_token_length = tokens
                return True
        step.messages = original
        return False

    def apply_context_folding(
        self,
        agent,
        chain: Chain,
        messages: Messages,
        tool_name: str,
        observation: Any,
        tool_call_id: str,
        tool_result_name: str,
        new_content: List[Dict[str, Any]],
    ) -> Tuple[Messages, bool]:
        """
        Apply context folding based on the tool that was just executed.

        Returns:
            (updated Messages, did_fold) where ``did_fold`` is True when history was
            replaced by a summarize fold (caller should refresh cumulative token counts).
        """
        tool_turn: Dict[str, Any] = {
            "role": "tool",
            "tool_call_id": tool_call_id,
            "tool_name": tool_result_name,
            "content": new_content,
        }

        # Currently we only support summarize; other tools are no-ops.
        if tool_name == "summarize" and isinstance(observation, str):
            # Before folding, append the full messages to the chain histories
            # so training can still access the original, unfused trajectory.
            chain.histories.append(messages.messages)

            # Delegate folding policy to the tool module to get a folded view
            # of the history up to this point, then append the tool message.
            # Default behavior: keep only the fresh summary (do not stack summaries).
            folded_turns = fold_messages_with_summarize(messages.messages, observation, keep_previous_summary=False)
            meta = messages.meta
            return Messages.from_turns(folded_turns, **meta), True

        # Default behavior for non-folding tools: just append the tool message.
        turns = messages.messages + [tool_turn]
        meta = messages.meta
        return Messages.from_turns(turns, **meta), False
