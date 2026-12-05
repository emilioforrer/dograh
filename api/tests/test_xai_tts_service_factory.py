from types import SimpleNamespace
from unittest.mock import patch
from urllib.parse import parse_qs, urlparse

import pytest
from pipecat.transcriptions.language import Language
from pydantic import ValidationError

from api.schemas.ai_model_configuration import EffectiveAIModelConfiguration
from api.services.configuration.check_validity import UserConfigurationValidator
from api.services.configuration.registry import (
    XAI_TTS_VOICES,
    ServiceProviders,
    XAITTSConfiguration,
)
from api.services.pipecat.audio_config import AudioConfig
from api.services.pipecat.service_factory import create_tts_service

XAI_SERVICE = "api.services.pipecat.service_factory.XAITTSService"


def test_xai_tts_configuration_defaults():
    config = XAITTSConfiguration(api_key="test-key")

    assert config.provider == ServiceProviders.XAI
    assert config.voice == "eve"
    assert config.language == "en"
    # xAI TTS has no model selector; a constant satisfies the shared contract.
    assert config.model == "xai-tts"
    assert XAI_TTS_VOICES == ["eve", "ara", "leo", "rex", "sal"]


def test_create_xai_tts_service_uses_websocket_streaming():
    user_config = SimpleNamespace(
        tts=SimpleNamespace(
            provider=ServiceProviders.XAI.value,
            api_key="test-key",
            model="xai-tts",
            voice="rex",
            language="en",
        )
    )
    audio_config = SimpleNamespace(
        transport_out_sample_rate=24000,
        transport_in_sample_rate=16000,
    )

    with patch("api.services.pipecat.service_factory.XAITTSService") as mock_service:
        create_tts_service(user_config, audio_config)

    assert mock_service.call_count == 1
    kwargs = mock_service.call_args.kwargs
    assert kwargs["api_key"] == "test-key"
    # Sample rate is resolved from the pipeline StartFrame, like other providers.
    assert "sample_rate" not in kwargs
    assert kwargs["settings"].voice == "rex"
    assert kwargs["settings"].language == Language.EN


def test_create_xai_tts_service_converts_language():
    user_config = SimpleNamespace(
        tts=SimpleNamespace(
            provider=ServiceProviders.XAI.value,
            api_key="test-key",
            model="xai-tts",
            voice="eve",
            language="fr",
        )
    )
    audio_config = SimpleNamespace(
        transport_out_sample_rate=24000,
        transport_in_sample_rate=16000,
    )

    with patch("api.services.pipecat.service_factory.XAITTSService") as mock_service:
        create_tts_service(user_config, audio_config)

    kwargs = mock_service.call_args.kwargs
    assert kwargs["settings"].language == Language.FR


def test_create_xai_tts_service_falls_back_to_english_for_unknown_language():
    user_config = SimpleNamespace(
        tts=SimpleNamespace(
            provider=ServiceProviders.XAI.value,
            api_key="test-key",
            model="xai-tts",
            voice="eve",
            language="not-a-language",
        )
    )
    audio_config = SimpleNamespace(
        transport_out_sample_rate=24000,
        transport_in_sample_rate=16000,
    )

    with patch("api.services.pipecat.service_factory.XAITTSService") as mock_service:
        create_tts_service(user_config, audio_config)

    kwargs = mock_service.call_args.kwargs
    assert kwargs["settings"].language == Language.EN


def test_create_xai_tts_service_preserves_auto_language():
    user_config = SimpleNamespace(
        tts=SimpleNamespace(
            provider=ServiceProviders.XAI.value,
            api_key="test-key",
            model="xai-tts",
            voice="eve",
            language="auto",
        )
    )
    audio_config = SimpleNamespace(
        transport_out_sample_rate=24000,
        transport_in_sample_rate=16000,
    )

    with patch("api.services.pipecat.service_factory.XAITTSService") as mock_service:
        create_tts_service(user_config, audio_config)

    kwargs = mock_service.call_args.kwargs
    assert kwargs["settings"].language == "auto"


def test_xai_is_registered_for_key_validation():
    validator = UserConfigurationValidator()
    assert ServiceProviders.XAI.value in validator._validator_map


def test_xai_key_validation_accepts_valid_key():
    validator = UserConfigurationValidator()
    with patch("api.services.configuration.check_validity.httpx.get") as mock_get:
        mock_get.return_value.status_code = 200
        assert validator._check_xai_api_key("xai", "xai-valid-key") is True
    # Validates against the TTS-scoped voices endpoint, not /v1/models.
    called_url = mock_get.call_args.args[0]
    assert called_url == "https://api.x.ai/v1/tts/voices"
    assert (
        mock_get.call_args.kwargs["headers"]["Authorization"] == "Bearer xai-valid-key"
    )


def test_xai_key_validation_rejects_bad_key():
    validator = UserConfigurationValidator()
    with patch("api.services.configuration.check_validity.httpx.get") as mock_get:
        mock_get.return_value.status_code = 401
        with pytest.raises(ValueError):
            validator._check_xai_api_key("xai", "bad-key")


def test_xai_key_validation_allows_scoped_key_without_voice_list_access():
    validator = UserConfigurationValidator()
    with patch("api.services.configuration.check_validity.httpx.get") as mock_get:
        mock_get.return_value.status_code = 403
        assert validator._check_xai_api_key("xai", "tts-scoped-key") is True


# --- Speaking rate --------------------------------------------------------------


def _xai_config(**tts):
    return EffectiveAIModelConfiguration.model_validate(
        {
            "tts": {
                "provider": "xai",
                "api_key": "test-key",
                "voice": "Carina",
                "language": "es-MX",
                **tts,
            }
        }
    )


def _create(config):
    return create_tts_service(
        config,
        AudioConfig(transport_in_sample_rate=16000, transport_out_sample_rate=16000),
    )


def _xai_settings(config):
    with patch(XAI_SERVICE) as mock_service:
        _create(config)
    mock_service.assert_called_once()
    return mock_service.call_args.kwargs["settings"]


def test_xai_speed_defaults_to_provider_default():
    assert XAITTSConfiguration(api_key="test-key").speed is None


@pytest.mark.parametrize("speed", [0.7, 1.0, 1.2, 1.5, None])
def test_xai_speed_survives_saved_configuration_and_reaches_service(speed):
    restored = EffectiveAIModelConfiguration.model_validate_json(
        _xai_config(speed=speed).model_dump_json()
    )

    settings = _xai_settings(restored)

    assert settings.voice == "Carina"
    assert settings.speed == speed


@pytest.mark.parametrize("speed", [0.69, 1.51, float("nan"), float("inf")])
def test_xai_rejects_invalid_speed(speed):
    with pytest.raises(ValidationError, match="speed"):
        XAITTSConfiguration(api_key="test-key", speed=speed)


@pytest.mark.parametrize("legacy", [False, True])
def test_xai_keeps_provider_default_when_speed_is_absent(legacy):
    # Saved configs and duck-typed configs without the field keep xAI's default.
    tts = {"provider": "xai", "api_key": "test-key", "voice": "eve", "language": "en"}
    config = (
        SimpleNamespace(tts=SimpleNamespace(**tts, model="xai-tts"))
        if legacy
        else EffectiveAIModelConfiguration.model_validate({"tts": tts})
    )

    assert _xai_settings(config).speed is None


def test_xai_speed_is_exposed_as_optional_bounded_number_in_form_schema():
    schema = XAITTSConfiguration.model_json_schema()
    speed = schema["properties"]["speed"]

    assert "speed" not in schema.get("required", [])
    assert speed["default"] is None
    assert {"type": "number", "minimum": 0.7, "maximum": 1.5} in speed["anyOf"]


@pytest.mark.parametrize("speed, expected", [(1.2, ["1.2"]), (None, None)])
def test_xai_speed_is_sent_on_the_websocket_url_only_when_set(speed, expected):
    # xAI reads the rate from the connection URL; an unset speed must not appear.
    service = _create(_xai_config(speed=speed))

    query = parse_qs(urlparse(service._build_url()).query)

    assert query["voice"] == ["Carina"]
    assert query.get("speed") == expected
