"""Unit tests for Milestone 0 configuration and logging."""

import logging

import pytest
from pydantic import ValidationError

from app.config.logging import get_logger, setup_logging
from app.config.settings import Settings, get_settings


def test_default_settings_load_cleanly() -> None:
    """Verify default Settings values without requiring a .env file."""
    settings = Settings(_env_file=None)
    assert settings.app_name == "CodeLens AI"
    assert settings.llm_provider == "gemini"
    assert settings.llm_temperature == 0.0
    assert settings.embedding_model == "BAAI/bge-small-en-v1.5"


def test_secret_str_masks_api_keys() -> None:
    """Ensure API keys are not exposed in plain text representations."""
    settings = Settings(_env_file=None, gemini_api_key="super-secret-key")
    assert "super-secret-key" not in repr(settings.gemini_api_key)
    assert settings.gemini_api_key is not None
    assert settings.gemini_api_key.get_secret_value() == "super-secret-key"


def test_invalid_temperature_raises_validation_error() -> None:
    """Verify Pydantic rejects out-of-range temperature values."""
    with pytest.raises(ValidationError):
        Settings(_env_file=None, llm_temperature=3.0)


def test_get_settings_is_cached() -> None:
    """Verify get_settings returns the same cached instance."""
    get_settings.cache_clear()
    first = get_settings()
    second = get_settings()
    assert first is second


def test_setup_logging_configures_level() -> None:
    """Verify logging setup applies the requested log level."""
    setup_logging("DEBUG")
    logger = get_logger("codelens.test")
    assert logging.getLogger().level == logging.DEBUG
    assert logger.name == "codelens.test"
