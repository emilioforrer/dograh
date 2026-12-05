"""Anthropic Claude service with Dograh's workflow-transition behavior."""

from loguru import logger

from pipecat.frames.frames import BotStoppedSpeakingFrame, FunctionCallsFromLLMInfoFrame
from pipecat.processors.frame_processor import FrameDirection
from pipecat.services.anthropic.llm import AnthropicLLMService
from pipecat.services.llm_service import LLMService
from pipecat.utils.text.alnum_utils import has_alnum

TOOL_RESULT_FOLLOW_UP_NOTICE = (
    "Write your next message to the customer now, "
    "following the instructions for this stage."
)


def append_tool_result_follow_up_notice(messages: list) -> bool:
    """Append a continuation instruction after a final tool-result-only message.

    Claude can answer a history ending in tool results with an empty turn. The
    notice is added only to request parameters, never to the stored context.
    """
    if not messages or messages[-1].get("role") != "user":
        return False
    content = messages[-1].get("content")
    if not isinstance(content, list) or not content:
        return False
    if not all(
        isinstance(block, dict) and block.get("type") == "tool_result"
        for block in content
    ):
        return False
    content.append({"type": "text", "text": TOOL_RESULT_FOLLOW_UP_NOTICE})
    return True


class DograhAnthropicLLMService(AnthropicLLMService):
    """Anthropic service that defers node transitions until speech ends."""

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self._response_generation: int | None = None
        self._response_text = ""
        self._collecting_function_calls = False

    async def _get_llm_invocation_params(self, context):
        params = await super()._get_llm_invocation_params(context)
        if append_tool_result_follow_up_notice(params.get("messages") or []):
            logger.debug(f"{self}: appended tool-result follow-up notice")
        return params

    async def process_frame(self, frame, direction: FrameDirection):
        if isinstance(frame, BotStoppedSpeakingFrame):
            # AnthropicLLMService.process_frame would forward this frame itself;
            # release the deferred transition first, then forward it once.
            await LLMService.process_frame(self, frame, direction)
            await self._run_pending_node_transition_function_calls(frame)
            await self.push_frame(frame, direction)
            return
        await super().process_frame(frame, direction)

    async def _process_context(self, context):
        self._response_generation = self._begin_tool_response()
        self._response_text = ""
        self._collecting_function_calls = True
        try:
            await super()._process_context(context)
        finally:
            self._collecting_function_calls = False

    async def _push_llm_text(self, text: str):
        if self._collecting_function_calls:
            self._response_text += text
        await super()._push_llm_text(text)

    async def run_function_calls(self, function_calls):
        if not self._collecting_function_calls:
            await super().run_function_calls(function_calls)
            return
        # Calls from the current response go through the shared deferral policy,
        # which calls back here, outside collection, when they are to run.
        self._collecting_function_calls = False
        function_calls = list(function_calls)
        if not function_calls:
            return
        await self.push_frame(
            FunctionCallsFromLLMInfoFrame(function_calls=function_calls),
            direction=FrameDirection.DOWNSTREAM,
        )
        await self._run_or_defer_function_calls(
            function_calls,
            text_generated=has_alnum(self._response_text),
            response_generation=self._response_generation,
        )
