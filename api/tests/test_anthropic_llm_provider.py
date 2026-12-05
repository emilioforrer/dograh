"""Direct Anthropic provider configuration, factory, validation and workflow behavior.

Real Dograh and Pipecat objects throughout; only the Anthropic SDK client, the
pipeline transport and function execution are replaced. No provider network calls.
"""

import asyncio
import copy
import inspect
import json
import os
import subprocess
import sys
import typing
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, call

import anthropic
import pytest
from pipecat.adapters.llm.schemas.function_schema import FunctionSchema
from pipecat.adapters.llm.schemas.tools_schema import ToolsSchema
from pipecat.clocks.system_clock import SystemClock
from pipecat.frames.frames import (
    BotStoppedSpeakingFrame,
    FunctionCallFromLLM,
    FunctionCallsFromLLMInfoFrame,
    InterruptionFrame,
    LLMTextFrame,
)
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.processors.frame_processor import FrameDirection, FrameProcessorSetup
from pipecat.services.anthropic.llm import AnthropicLLMService
from pipecat.utils.asyncio.task_manager import TaskManager
from pydantic import TypeAdapter, ValidationError

from api.schemas.ai_model_configuration import EffectiveAIModelConfiguration
from api.services.configuration.check_validity import UserConfigurationValidator
from api.services.configuration.registry import (
    ANTHROPIC_MODELS,
    REGISTRY,
    AnthropicLLMConfiguration,
    LLMConfig,
    ServiceConfig,
    ServiceProviders,
    ServiceType,
)
from api.services.pipecat.anthropic_llm import (
    TOOL_RESULT_FOLLOW_UP_NOTICE,
    DograhAnthropicLLMService,
    append_tool_result_follow_up_notice,
)
from api.services.pipecat.fallback_llm import FallbackLLMProcessor
from api.services.pipecat.service_factory import (
    create_llm_service,
    create_llm_service_from_provider,
    create_llm_service_with_model_override,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
FAKE_KEY = "sk-ant-test-offline"


# ---------------------------------------------------------------------------
# Configuration and generated schema (SEAM-001, CP-001, EH-003)
# ---------------------------------------------------------------------------


def _union_members(annotation):
    """Classes reachable through nested Annotated/Union type arguments."""
    if isinstance(annotation, type):
        return {annotation}
    members = set()
    for arg in typing.get_args(annotation):
        members |= _union_members(arg)
    return members


def test_registry_and_discriminator():
    assert REGISTRY[ServiceType.LLM][ServiceProviders.ANTHROPIC] is (
        AnthropicLLMConfiguration
    )
    assert ServiceProviders.ANTHROPIC.value == "anthropic"
    assert AnthropicLLMConfiguration.provider_definition.title == "Anthropic"
    config = TypeAdapter(LLMConfig).validate_python(
        {"provider": "anthropic", "api_key": FAKE_KEY}
    )
    assert isinstance(config, AnthropicLLMConfiguration)
    assert config.model == "claude-haiku-5-5"
    assert config.temperature is None
    assert config.reasoning_effort is None
    # ServiceConfig already composes LLMConfig; no separate union entry exists.
    assert AnthropicLLMConfiguration in _union_members(ServiceConfig)


@pytest.mark.asyncio
async def test_saved_anthropic_configuration_schema_round_trip():
    from api.routes.user import get_default_configurations

    schema = (await get_default_configurations()).llm["anthropic"]
    assert schema["title"] == "Anthropic"
    model = schema["properties"]["model"]
    assert model["default"] == "claude-haiku-5-5"
    assert (
        model["examples"]
        == ANTHROPIC_MODELS
        == [
            "claude-haiku-5-5",
            "claude-sonnet-5-5",
            "claude-opus-5-5",
        ]
    )
    assert model["allow_custom_input"] is True
    effort = schema["properties"]["reasoning_effort"]
    assert effort["default"] is None
    assert {"enum": ["low", "medium", "high"], "type": "string"} in effort["anyOf"]

    saved = EffectiveAIModelConfiguration.model_validate(
        {
            "llm": {
                "provider": "anthropic",
                "api_key": FAKE_KEY,
                "model": "claude-haiku-5-5",
                "reasoning_effort": "medium",
            }
        }
    ).model_dump_json(exclude_none=True)
    reloaded = EffectiveAIModelConfiguration.model_validate_json(saved)
    assert isinstance(reloaded.llm, AnthropicLLMConfiguration)
    assert reloaded.llm.reasoning_effort == "medium"
    assert reloaded.llm.model == "claude-haiku-5-5"
    assert json.loads(saved)["llm"]["reasoning_effort"] == "medium"

    # A configuration saved without the optional field keeps provider defaults.
    sparse = EffectiveAIModelConfiguration.model_validate_json(
        json.dumps({"llm": {"provider": "anthropic", "api_key": FAKE_KEY}})
    )
    assert sparse.llm.reasoning_effort is None
    assert sparse.llm.model == "claude-haiku-5-5"


@pytest.mark.parametrize(
    "model",
    [
        "claude-haiku-5-5",
        "claude-sonnet-5-5",
        "claude-opus-5-5",
        "claude-haiku-4-5",
        "claude-haiku-5-5-20261101",
    ],
)
def test_custom_and_listed_models_are_accepted(model):
    config = AnthropicLLMConfiguration(api_key=FAKE_KEY, model=model)
    assert config.model == model


@pytest.mark.parametrize("effort", [None, "low", "medium", "high"])
def test_reasoning_effort_validation_accepts_supported_values(effort):
    assert (
        AnthropicLLMConfiguration(api_key=FAKE_KEY, reasoning_effort=effort)
    ).reasoning_effort == effort


@pytest.mark.parametrize(
    "effort",
    ["", "xhigh", "max", "MEDIUM", "none", 1, True],
    ids=["empty", "xhigh", "max", "uppercase", "none-string", "int", "bool"],
)
def test_reasoning_effort_validation(effort):
    with pytest.raises(ValidationError):
        AnthropicLLMConfiguration(api_key=FAKE_KEY, reasoning_effort=effort)


@pytest.mark.parametrize("temperature", [-0.01, 1.01, float("nan"), float("inf")])
def test_direct_claude_temperature_rules_reject_out_of_range(temperature):
    with pytest.raises(ValidationError):
        AnthropicLLMConfiguration(
            api_key=FAKE_KEY, model="claude-haiku-4-5", temperature=temperature
        )


def test_haiku_5_5_temperature_is_normalized_to_omission():
    config = AnthropicLLMConfiguration(api_key=FAKE_KEY, temperature=0.4)
    assert config.temperature is None


# ---------------------------------------------------------------------------
# Factory construction (SEAM-003, CP-001, EH-002)
# ---------------------------------------------------------------------------

EFFORT_CASES = [None, "low", "medium", "high"]
CLAUDE_MODEL_CASES = [
    "claude-haiku-5-5",
    "claude-sonnet-5-5",
    "claude-opus-5-5",
    "claude-haiku-4-5",
    "claude-opus-4-7",
    "claude-haiku-5-5-20261101",
]
CONSTRUCTION_PATH_CASES = ["direct", "primary", "fallback", "model_override"]


def _anthropic_config(model, effort):
    return {
        "provider": "anthropic",
        "api_key": FAKE_KEY,
        "model": model,
        "reasoning_effort": effort,
    }


def _build(path, model, effort):
    if path == "direct":
        return create_llm_service_from_provider(
            "anthropic", model, FAKE_KEY, reasoning_effort=effort
        )
    if path == "primary":
        config = EffectiveAIModelConfiguration.model_validate(
            {"llm": _anthropic_config(model, effort)}
        )
        return create_llm_service(config)
    if path == "fallback":
        config = EffectiveAIModelConfiguration.model_validate(
            {
                "llm": {"provider": "openai", "api_key": "sk-test", "model": "gpt-4.1"},
                "llm_fallback": {
                    "version": 1,
                    "rules": [
                        {
                            "condition": {"type": "error"},
                            "target": _anthropic_config(model, effort),
                        }
                    ],
                },
            }
        )
        composite = create_llm_service(config)
        assert isinstance(composite, FallbackLLMProcessor)
        service = composite._services[1]
        assert service._enable_direct_mode is True
        return service
    assert path == "model_override"
    config = EffectiveAIModelConfiguration.model_validate(
        {"llm": _anthropic_config("claude-haiku-5-5", effort)}
    )
    return create_llm_service_with_model_override(config, model)


@pytest.mark.parametrize("path", CONSTRUCTION_PATH_CASES)
@pytest.mark.parametrize("model", CLAUDE_MODEL_CASES)
@pytest.mark.parametrize("effort", EFFORT_CASES)
def test_provider_settings_exhaustive_matrix(path, model, effort):
    """CP-001: model, effort and caching survive every construction path."""
    service = _build(path, model, effort)
    assert type(service) is DograhAnthropicLLMService
    assert service._settings.model == model
    assert service._settings.enable_prompt_caching is True
    assert service._settings.effort == effort
    assert service._output_config() == ({"effort": effort} if effort else {})


def test_factory_defaults_to_no_effort_and_prompt_caching():
    service = create_llm_service_from_provider(
        "anthropic", "claude-haiku-5-5", FAKE_KEY
    )
    assert isinstance(service, DograhAnthropicLLMService)
    assert service._settings.model == "claude-haiku-5-5"
    assert service._settings.enable_prompt_caching is True
    assert service._settings.effort is None
    # Blank effort leaves the model default to Pipecat: effort "low" on Haiku 5.5.
    params = {"model": "claude-haiku-5-5"}
    service._maybe_apply_thinking_default(params)
    assert params["output_config"] == {"effort": "low"}


def test_empty_direct_effort_adds_no_explicit_setting():
    service = create_llm_service_from_provider(
        "anthropic", "claude-haiku-5-5", FAKE_KEY, reasoning_effort=""
    )
    assert service._settings.effort is None


def test_central_factory_passes_reasoning_effort():
    config = AnthropicLLMConfiguration(api_key=FAKE_KEY, reasoning_effort="medium")
    service = create_llm_service(SimpleNamespace(llm=config))
    assert isinstance(service, DograhAnthropicLLMService)
    assert service._settings.effort == "medium"
    assert service._settings.enable_prompt_caching is True


def test_fallback_and_model_override_preserve_anthropic_settings():
    target = _anthropic_config("claude-sonnet-5-5", "high")
    config = EffectiveAIModelConfiguration.model_validate(
        {
            "llm": _anthropic_config("claude-haiku-5-5", "medium"),
            "llm_fallback": {
                "version": 1,
                "rules": [
                    {
                        "condition": {"type": "no_output", "after_ms": 900},
                        "target": target,
                    },
                    {"condition": {"type": "error"}, "target": target},
                ],
            },
        }
    )
    composite = create_llm_service(config)
    assert isinstance(composite, FallbackLLMProcessor)
    primary, backup = composite._services
    assert isinstance(primary, DograhAnthropicLLMService)
    assert isinstance(backup, DograhAnthropicLLMService)
    assert (primary._settings.model, primary._settings.effort) == (
        "claude-haiku-5-5",
        "medium",
    )
    assert (backup._settings.model, backup._settings.effort) == (
        "claude-sonnet-5-5",
        "high",
    )

    override = create_llm_service_with_model_override(
        EffectiveAIModelConfiguration.model_validate(
            {"llm": _anthropic_config("claude-haiku-4-5", "low") | {"temperature": 0.6}}
        ),
        "claude-opus-5-5",
    )
    assert override._settings.model == "claude-opus-5-5"
    assert override._settings.effort == "low"
    # The override re-resolves temperature for the new model.
    assert isinstance(override._settings.temperature, anthropic.NotGiven)


def test_reasoning_effort_is_appended_keyword_only():
    parameters = list(inspect.signature(create_llm_service_from_provider).parameters)
    assert parameters == [
        "provider",
        "model",
        "api_key",
        "correlation_id",
        "base_url",
        "endpoint",
        "aws_access_key",
        "aws_secret_key",
        "aws_region",
        "project_id",
        "location",
        "credentials",
        "enable_direct_mode",
        "temperature",
        "bill_to",
        "provider_order",
        "usage_context",
        "reasoning_effort",
    ]
    effort = inspect.signature(create_llm_service_from_provider).parameters[
        "reasoning_effort"
    ]
    assert effort.kind is inspect.Parameter.KEYWORD_ONLY
    assert effort.default is None


@pytest.mark.parametrize(
    "provider, model",
    [
        ("openai", "gpt-4.1"),
        ("openai", "gpt-5"),
        ("groq", "llama-3.3-70b-versatile"),
        ("openrouter", "anthropic/claude-sonnet-4"),
        ("dograh", "default"),
        ("sarvam", "sarvam-105b"),
    ],
)
def test_non_anthropic_providers_ignore_reasoning_effort(provider, model):
    """BR-004: the setting is read only by the Anthropic branch."""
    plain = create_llm_service_from_provider(provider, model, "test-key")
    with_effort = create_llm_service_from_provider(
        provider, model, "test-key", reasoning_effort="high"
    )
    assert type(plain) is type(with_effort)
    assert repr(plain._settings) == repr(with_effort._settings)


def test_anthropic_import_is_lazy_and_other_providers_survive_missing_sdk():
    """QR-003 / EH-002, in a fresh interpreter so module state stays isolated."""
    script = """
import sys
import api.services.configuration.check_validity
import api.services.pipecat.service_factory as factory

assert "anthropic" not in sys.modules, "anthropic imported eagerly"
assert "api.services.pipecat.anthropic_llm" not in sys.modules, "adapter imported eagerly"

sys.modules["anthropic"] = None  # the SDK is not installed
factory.create_llm_service_from_provider("openai", "gpt-4.1", "sk-test")
try:
    factory.create_llm_service_from_provider("anthropic", "claude-haiku-5-5", "sk-ant")
except Exception as exc:
    print("ANTHROPIC_FAILED", type(exc).__name__, exc)
else:
    raise SystemExit("Anthropic service constructed without its SDK")
print("OPENAI_OK")
"""
    result = subprocess.run(
        [sys.executable, "-c", script],
        check=False,
        cwd=REPO_ROOT,
        env=os.environ.copy(),
        capture_output=True,
        text=True,
        timeout=300,
    )
    assert result.returncode == 0, result.stdout[-2000:] + result.stderr[-4000:]
    assert "OPENAI_OK" in result.stdout
    assert "ANTHROPIC_FAILED" in result.stdout
    assert "anthropic" in result.stdout.split("ANTHROPIC_FAILED", 1)[1].lower()


# ---------------------------------------------------------------------------
# Connection validation (SEAM-002, EH-001)
# ---------------------------------------------------------------------------

INVALID_KEY_MESSAGE = (
    "Invalid Anthropic API key. The key was rejected by the Anthropic API. "
    "Please check that your API key is correct and active."
)


def _sdk(monkeypatch, rejected=()):
    clients = {}

    def construct(*, api_key):
        client = Mock()
        if api_key in rejected:
            client.models.list.side_effect = Exception(
                f"401 invalid x-api-key {api_key}"
            )
        clients[api_key] = client
        return client

    constructor = Mock(side_effect=construct)
    monkeypatch.setattr(anthropic, "Anthropic", constructor)
    return constructor, clients


def test_validate_connection_checks_every_anthropic_key(monkeypatch):
    constructor, clients = _sdk(monkeypatch)
    config = AnthropicLLMConfiguration(api_key=["sk-ant-one", "sk-ant-two"])
    UserConfigurationValidator().validate_connection(config)
    assert [c.kwargs for c in constructor.call_args_list] == [
        {"api_key": "sk-ant-one"},
        {"api_key": "sk-ant-two"},
    ]
    for client in clients.values():
        assert client.models.list.call_args_list == [call(limit=1)]


def test_validate_connection_rejects_invalid_anthropic_key(monkeypatch):
    _sdk(monkeypatch, rejected={"sk-ant-bad"})
    with pytest.raises(ValueError) as single:
        UserConfigurationValidator().validate_connection(
            AnthropicLLMConfiguration(api_key="sk-ant-bad")
        )
    assert str(single.value) == f"Key 1: {INVALID_KEY_MESSAGE}"

    with pytest.raises(ValueError) as pool:
        UserConfigurationValidator().validate_connection(
            AnthropicLLMConfiguration(api_key=["sk-ant-good", "sk-ant-bad"])
        )
    assert str(pool.value) == f"Key 2: {INVALID_KEY_MESSAGE}"
    for error in (single, pool):
        assert "sk-ant" not in str(error.value)
        assert "401" not in str(error.value)


# ---------------------------------------------------------------------------
# Workflow transition timing (SEAM-004, CP-002, EH-004, EH-005)
# ---------------------------------------------------------------------------


def _usage():
    return SimpleNamespace(
        input_tokens=10,
        output_tokens=5,
        cache_creation_input_tokens=0,
        cache_read_input_tokens=0,
        output_tokens_details=None,
    )


def _text_events(text):
    return [
        SimpleNamespace(
            type="content_block_start", content_block=SimpleNamespace(type="text")
        ),
        SimpleNamespace(type="content_block_delta", delta=SimpleNamespace(text=text)),
    ]


def _tool_events(name, tool_id="toolu_1", arguments="{}"):
    return [
        SimpleNamespace(
            type="content_block_start",
            content_block=SimpleNamespace(type="tool_use", id=tool_id, name=name),
        ),
        SimpleNamespace(
            type="content_block_delta", delta=SimpleNamespace(partial_json=arguments)
        ),
    ]


def _install_stream(service, *steps, stop_reason="end_turn"):
    """Replace only the Anthropic SDK client with a deterministic stream."""
    requests = []

    async def create(**params):
        requests.append(copy.deepcopy(params))

        async def events():
            yield SimpleNamespace(
                type="message_start", message=SimpleNamespace(usage=_usage())
            )
            for step in steps:
                if isinstance(step, BaseException):
                    raise step
                yield step
            yield SimpleNamespace(
                type="message_delta",
                delta=SimpleNamespace(stop_reason=stop_reason, stop_details=None),
                usage=_usage(),
            )

        return events()

    service._client = SimpleNamespace(
        beta=SimpleNamespace(messages=SimpleNamespace(create=create))
    )
    return requests


def _instrumented(*, effort="medium"):
    service = create_llm_service_from_provider(
        "anthropic", "claude-haiku-5-5", FAKE_KEY, reasoning_effort=effort
    )
    service._setup = FrameProcessorSetup(
        clock=SystemClock(),
        task_manager=TaskManager(),
        pipeline_worker=SimpleNamespace(app_resources={}, worker_runner=None),
    )
    service.push_error = AsyncMock()
    frames, calls = [], []

    async def push(frame, direction=FrameDirection.DOWNSTREAM):
        frames.append(frame)

    service.push_frame = push

    async def broadcast(frame_class, **kwargs):
        frames.append(frame_class(**kwargs))

    service.broadcast_frame = broadcast

    async def handler(params):
        pass

    service.register_function("go", handler, is_node_transition=True)
    service.register_function("other_node", handler, is_node_transition=True)
    service.register_function("save", handler)

    async def inline(items):
        calls.extend(item.function_name for item in items)

    service._run_parallel_function_calls = inline
    service._run_sequential_function_calls = inline
    return service, frames, calls


def _context():
    return LLMContext(
        messages=[{"role": "user", "content": "I am not interested."}],
        tools=ToolsSchema(
            standard_tools=[
                FunctionSchema("go", "Next node", {}, []),
                FunctionSchema("save", "Save", {}, []),
            ]
        ),
    )


def _count(frames, frame_type):
    return sum(isinstance(frame, frame_type) for frame in frames)


async def _bot_stopped(service, frames, **kwargs):
    before = _count(frames, BotStoppedSpeakingFrame)
    await service.process_frame(
        BotStoppedSpeakingFrame(**kwargs), FrameDirection.DOWNSTREAM
    )
    # Forwarded exactly once, never duplicated by the Anthropic base class.
    assert _count(frames, BotStoppedSpeakingFrame) == before + 1


@pytest.mark.asyncio
async def test_transition_after_speech_waits_for_bot_to_stop_speaking():
    service, frames, calls = _instrumented()
    requests = _install_stream(
        service,
        *_text_events("I understand."),
        *_tool_events("go"),
        stop_reason="tool_use",
    )
    await service._process_context(_context())
    service.push_error.assert_not_awaited()
    assert requests[0]["output_config"] == {"effort": "medium"}
    assert "I understand." in "".join(
        f.text for f in frames if isinstance(f, LLMTextFrame)
    )
    info = [f for f in frames if isinstance(f, FunctionCallsFromLLMInfoFrame)]
    assert [[c.function_name for c in f.function_calls] for f in info] == [["go"]]
    assert calls == []

    await _bot_stopped(service, frames)
    assert calls == ["go"]


@pytest.mark.asyncio
async def test_silent_transition_runs_immediately():
    service, frames, calls = _instrumented()
    _install_stream(service, *_tool_events("go"), stop_reason="tool_use")
    await service._process_context(_context())
    service.push_error.assert_not_awaited()
    assert calls == ["go"]
    await _bot_stopped(service, frames)
    assert calls == ["go"]


@pytest.mark.asyncio
async def test_transition_runs_exactly_once_after_playback():
    service, frames, calls = _instrumented()
    _install_stream(
        service,
        *_text_events("One moment."),
        *_tool_events("go"),
        stop_reason="tool_use",
    )
    await service._process_context(_context())
    assert calls == []
    for _ in range(3):
        await _bot_stopped(service, frames)
    assert calls == ["go"]


RESPONSE_TEXT_CASES = {
    "empty": [],
    "whitespace": ["  \n "],
    "punctuation": ["...", "!"],
    "markup": ['<break time="1s"/>'],
    "alnum": ["I understand."],
    "split-alnum": ["I under", "stand."],
}
SPEAKABLE = {"alnum", "split-alnum"}
TOOL_CALL_SHAPE_CASES = {
    "none": [],
    "single-transition": ["go"],
    "single-ordinary": ["save"],
    "transition-and-ordinary": ["go", "save"],
    "two-transitions": ["go", "other_node"],
}


def _call(name, index=0):
    return FunctionCallFromLLM(
        context=None, tool_call_id=f"toolu_{index}", function_name=name, arguments={}
    )


def _fake_base(monkeypatch, service, chunks, names, *, before_calls=None, error=None):
    """Stand in for the base response producer; the Dograh override stays real."""

    async def produce(self, context):
        for text in chunks:
            await self._push_llm_text(text)
        if before_calls:
            before_calls()
        if error is not None:
            raise error
        await self.run_function_calls([_call(n, i) for i, n in enumerate(names)])

    monkeypatch.setattr(AnthropicLLMService, "_process_context", produce)


@pytest.mark.asyncio
@pytest.mark.parametrize("shape", TOOL_CALL_SHAPE_CASES)
@pytest.mark.parametrize("text", RESPONSE_TEXT_CASES)
async def test_transition_policy_exhaustive_matrix(monkeypatch, text, shape):
    """CP-002: only speakable text plus one transition waits for playback."""
    service, frames, calls = _instrumented()
    names = TOOL_CALL_SHAPE_CASES[shape]
    _fake_base(monkeypatch, service, RESPONSE_TEXT_CASES[text], names)
    await service._process_context(None)

    deferred = text in SPEAKABLE and shape == "single-transition"
    assert calls == ([] if deferred else names)
    assert _count(frames, FunctionCallsFromLLMInfoFrame) == (1 if names else 0)
    assert service._collecting_function_calls is False

    await _bot_stopped(service, frames)
    await _bot_stopped(service, frames)
    assert calls == names


@pytest.mark.asyncio
async def test_skip_tts_runs_spoken_transition_immediately(monkeypatch):
    service, _frames, calls = _instrumented()
    service._skip_tts = True
    _fake_base(monkeypatch, service, ["I understand."], ["go"])
    await service._process_context(None)
    assert calls == ["go"]


@pytest.mark.asyncio
async def test_interrupted_or_stale_transition_uses_base_guards(monkeypatch):
    # Interrupted while the response is still streaming: transition dropped,
    # ordinary calls still run (base _run_or_defer_function_calls policy).
    service, frames, calls = _instrumented()
    _fake_base(
        monkeypatch,
        service,
        ["I understand."],
        ["go", "save"],
        before_calls=lambda: service._interrupt_tool_response(InterruptionFrame()),
    )
    await service._process_context(None)
    await _bot_stopped(service, frames)
    assert calls == ["save"]

    # Deferred, then playback is interrupted: the transition never runs.
    service, frames, calls = _instrumented()
    _fake_base(monkeypatch, service, ["I understand."], ["go"])
    await service._process_context(None)
    await _bot_stopped(service, frames, interrupted=True)
    await _bot_stopped(service, frames)
    assert calls == []

    # Deferred, then a new response starts: the stale transition is discarded.
    service, frames, calls = _instrumented()
    _fake_base(monkeypatch, service, ["I understand."], ["go"])
    await service._process_context(None)
    _fake_base(monkeypatch, service, ["Sorry, go on."], [])
    await service._process_context(None)
    await _bot_stopped(service, frames)
    assert calls == []


@pytest.mark.asyncio
async def test_response_collection_flag_resets_on_error(monkeypatch):
    service, _frames, calls = _instrumented()
    error = RuntimeError("stream failed")
    _fake_base(monkeypatch, service, ["Partial"], ["go"], error=error)
    with pytest.raises(RuntimeError) as raised:
        await service._process_context(None)
    assert raised.value is error
    assert service._collecting_function_calls is False

    # Later calls (e.g. a released deferral) bypass response collection.
    await service.run_function_calls([_call("save")])
    assert calls == ["save"]


@pytest.mark.asyncio
async def test_cancelled_stream_propagates_and_resets_collection():
    service, frames, calls = _instrumented()
    _install_stream(service, *_text_events("Hello"), asyncio.CancelledError())
    with pytest.raises(asyncio.CancelledError):
        await service._process_context(_context())
    assert service._collecting_function_calls is False
    await _bot_stopped(service, frames)
    assert calls == []


# ---------------------------------------------------------------------------
# Tool-result follow-up notice (SEAM-005, CP-003)
# ---------------------------------------------------------------------------

NOTICE_BLOCK = {"type": "text", "text": TOOL_RESULT_FOLLOW_UP_NOTICE}


def _tool_result(tool_id="t1", cache=False):
    block = {
        "type": "tool_result",
        "tool_use_id": tool_id,
        "content": '{"status": "done"}',
    }
    if cache:
        block["cache_control"] = {"type": "ephemeral"}
    return block


_TOOL_USE = {
    "role": "assistant",
    "content": [{"type": "tool_use", "id": "t1", "name": "objection", "input": {}}],
}
MESSAGE_HISTORY_CASES = {
    "one-tool-result": (
        [_TOOL_USE, {"role": "user", "content": [_tool_result()]}],
        True,
    ),
    "cached-tool-result": (
        [_TOOL_USE, {"role": "user", "content": [_tool_result(cache=True)]}],
        True,
    ),
    "many-tool-results": (
        [
            _TOOL_USE,
            {
                "role": "user",
                "content": [_tool_result("t1"), _tool_result("t2", cache=True)],
            },
        ],
        True,
    ),
    "empty-history": ([], False),
    "assistant-final": ([{"role": "user", "content": "Hi"}, _TOOL_USE], False),
    "string-content": ([{"role": "user", "content": "Hello"}], False),
    "empty-content-list": ([{"role": "user", "content": []}], False),
    "text-only": (
        [{"role": "user", "content": [{"type": "text", "text": "Hello"}]}],
        False,
    ),
    "mixed-tool-result-and-text": (
        [
            {
                "role": "user",
                "content": [_tool_result(), {"type": "text", "text": "Continue"}],
            }
        ],
        False,
    ),
    "non-dict-block": ([{"role": "user", "content": [_tool_result(), "raw"]}], False),
}


@pytest.mark.parametrize("case", MESSAGE_HISTORY_CASES)
def test_notice_predicate_exhaustive_matrix(case):
    """CP-003: mutation if and only if the final message is tool results only."""
    template, expected = MESSAGE_HISTORY_CASES[case]
    messages = copy.deepcopy(template)
    original = copy.deepcopy(messages)

    assert append_tool_result_follow_up_notice(messages) is expected

    if expected:
        assert messages[:-1] == original[:-1]
        assert messages[-1]["role"] == "user"
        # Every existing block, cache controls included, is kept as it was.
        assert messages[-1]["content"] == [*original[-1]["content"], NOTICE_BLOCK]
    else:
        assert messages == original


@pytest.mark.asyncio
async def test_invocation_params_append_notice_only_for_tool_result_only_history():
    service, _frames, _calls = _instrumented()
    tool_history = LLMContext(
        messages=[
            {"role": "user", "content": "I am not interested."},
            {
                "role": "assistant",
                "tool_calls": [
                    {
                        "id": "t1",
                        "type": "function",
                        "function": {"name": "go", "arguments": "{}"},
                    }
                ],
            },
            {"role": "tool", "tool_call_id": "t1", "content": '{"status": "done"}'},
        ]
    )
    params = await service._get_llm_invocation_params(tool_history)
    final = params["messages"][-1]
    assert final["role"] == "user"
    assert [block["type"] for block in final["content"]] == ["tool_result", "text"]
    assert final["content"][-1] == NOTICE_BLOCK
    # Prompt caching keeps its breakpoint on the tool result.
    assert final["content"][0]["cache_control"] == {"type": "ephemeral"}

    customer = LLMContext(messages=[{"role": "user", "content": "Hello"}])
    params = await service._get_llm_invocation_params(customer)
    assert all(
        block.get("text") != TOOL_RESULT_FOLLOW_UP_NOTICE
        for message in params["messages"]
        for block in (
            message["content"] if isinstance(message["content"], list) else []
        )
    )


@pytest.mark.asyncio
async def test_invocation_notice_is_not_persisted():
    service, _frames, _calls = _instrumented()
    context = LLMContext(
        messages=[
            {"role": "user", "content": "I am not interested."},
            {
                "role": "assistant",
                "tool_calls": [
                    {
                        "id": "t1",
                        "type": "function",
                        "function": {"name": "go", "arguments": "{}"},
                    }
                ],
            },
            {"role": "tool", "tool_call_id": "t1", "content": '{"status": "done"}'},
        ]
    )
    before = copy.deepcopy(context.get_messages())
    requests = _install_stream(service, *_text_events("Let me explain."))
    await service._process_context(context)
    await service._process_context(context)
    service.push_error.assert_not_awaited()

    assert context.get_messages() == before
    for request in requests:
        final = request["messages"][-1]["content"]
        assert final.count(NOTICE_BLOCK) == 1
        assert final[-1] == NOTICE_BLOCK
