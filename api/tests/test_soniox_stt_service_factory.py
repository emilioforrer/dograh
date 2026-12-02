import json
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import pytest
from pipecat.frames.frames import InterimTranscriptionFrame, TranscriptionFrame
from pipecat.services.settings import NOT_GIVEN
from pipecat.services.soniox.stt import SonioxSTTService
from pipecat.transcriptions.language import Language
from pydantic import TypeAdapter

from api.services.configuration.options import SONIOX_STT_LANGUAGES, SONIOX_STT_MODELS
from api.services.configuration.registry import (
    ServiceProviders,
    SonioxSTTConfiguration,
    STTConfig,
)
from api.services.pipecat.audio_config import AudioConfig
from api.services.pipecat.service_factory import (
    create_stt_service,
    stt_uses_external_turns,
)
from api.services.pipecat.soniox_stt import DograhSonioxSTTService

FACTORY_SONIOX = "api.services.pipecat.service_factory.DograhSonioxSTTService"


def _audio_config() -> AudioConfig:
    return AudioConfig(
        transport_in_sample_rate=16000,
        transport_out_sample_rate=16000,
    )


def _soniox_config(**stt) -> SimpleNamespace:
    config = TypeAdapter(STTConfig).validate_python(
        {"provider": "soniox", "api_key": "test-key", **stt}
    )
    return SimpleNamespace(stt=config)


def test_soniox_stt_configuration_exposes_defaults_and_languages():
    config = SonioxSTTConfiguration(api_key="test-key")
    language_schema = SonioxSTTConfiguration.model_json_schema()["properties"][
        "language"
    ]

    assert config.provider == ServiceProviders.SONIOX
    assert config.model == "stt-rt-v6"
    assert config.language == "multi"
    assert SONIOX_STT_MODELS == ("stt-rt-v6", "stt-rt-v5")
    assert "multi" in SONIOX_STT_LANGUAGES
    assert "hi" in SONIOX_STT_LANGUAGES
    assert language_schema["examples"] == list(SONIOX_STT_LANGUAGES)


def test_soniox_stt_config_parses_from_stt_union():
    user_config = _soniox_config(language="hi")

    assert isinstance(user_config.stt, SonioxSTTConfiguration)
    assert user_config.stt.language == "hi"


def test_soniox_stt_uses_local_turns_with_language_hint():
    user_config = _soniox_config(language="hi")

    assert not stt_uses_external_turns(user_config)

    with patch(FACTORY_SONIOX) as stt_service:
        create_stt_service(user_config, _audio_config())

    stt_service.assert_called_once()
    kwargs = stt_service.call_args.kwargs
    assert kwargs["api_key"] == "test-key"
    assert kwargs["sample_rate"] == 16000
    assert kwargs["vad_force_turn_endpoint"] is True
    assert kwargs["settings"].model == "stt-rt-v6"
    assert kwargs["settings"].language_hints == [Language.HI]


def test_soniox_stt_multi_language_sends_no_hints():
    user_config = _soniox_config()

    with patch(FACTORY_SONIOX) as stt_service:
        create_stt_service(user_config, _audio_config())

    kwargs = stt_service.call_args.kwargs
    assert kwargs["settings"].language_hints is NOT_GIVEN
    assert kwargs["settings"].context is NOT_GIVEN


def test_soniox_stt_passes_keyterms_as_context_terms():
    user_config = _soniox_config(language="en")

    with patch(FACTORY_SONIOX) as stt_service:
        create_stt_service(user_config, _audio_config(), keyterms=["Dograh", "Soniox"])

    kwargs = stt_service.call_args.kwargs
    assert kwargs["settings"].context.terms == ["Dograh", "Soniox"]


def _real_service(user_config) -> DograhSonioxSTTService:
    return create_stt_service(user_config, _audio_config())


async def _sent_config(service: DograhSonioxSTTService) -> dict:
    websocket = AsyncMock()
    with (
        patch.object(service, "_websocket_connect", AsyncMock(return_value=websocket)),
        patch.object(service, "_call_event_handler", AsyncMock()),
    ):
        await service._connect_websocket()
    return json.loads(websocket.send.call_args_list[0].args[0])


@pytest.mark.asyncio
async def test_soniox_connect_enables_endpoint_detection():
    """Guards the "Sí" fix: pipecat must keep Soniox endpoints on as a VAD backstop."""
    service = _real_service(_soniox_config(language="es"))

    config = await _sent_config(service)

    assert config["enable_endpoint_detection"] is True
    # No Dograh override of the bound: pipecat completes the unset setting to
    # None, so Soniox applies its own default delay.
    assert config["max_endpoint_delay_ms"] is None
    # The local VAD still forces finalize and no external turns are proposed.
    assert service._vad_force_turn_endpoint is True
    assert service.service_metadata_frame().user_turn_strategies is None


@pytest.mark.asyncio
@pytest.mark.parametrize("text", ["", " ", "  \n"])
async def test_soniox_drops_empty_interim_transcriptions(text):
    service = _real_service(_soniox_config(language="es"))
    frame = InterimTranscriptionFrame(text=text, user_id="", timestamp="")
    with patch.object(SonioxSTTService, "push_frame", AsyncMock()) as parent_push:
        await service.push_frame(frame)
    parent_push.assert_not_called()


@pytest.mark.asyncio
async def test_soniox_keeps_interim_and_final_transcriptions_with_text():
    service = _real_service(_soniox_config(language="es"))
    frames = [
        InterimTranscriptionFrame(text="ana.martinez", user_id="", timestamp=""),
        TranscriptionFrame(text=" ", user_id="", timestamp=""),
        TranscriptionFrame(text="ana.martinez84@gmail.com", user_id="", timestamp=""),
    ]
    with patch.object(SonioxSTTService, "push_frame", AsyncMock()) as parent_push:
        for frame in frames:
            await service.push_frame(frame)
    assert [c.args[0] for c in parent_push.call_args_list] == frames
