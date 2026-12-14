"""Start-up config validation."""

from __future__ import annotations

import pytest

from scout.config import MissingConfigError, validate_env


def test_missing_key_raises_clear_error_naming_the_variable() -> None:
    """A missing key must fail at start-up with its name, not later as a vague API error."""
    environ = {"ADZUNA_APP_ID": "test-id", "GOOGLE_API_KEY": "test-key"}

    with pytest.raises(MissingConfigError) as excinfo:
        validate_env(environ)

    message = str(excinfo.value)
    assert "ADZUNA_APP_KEY" in message
    assert ".env.example" in message


BASE = {"ADZUNA_APP_ID": "i", "ADZUNA_APP_KEY": "k", "GOOGLE_API_KEY": "g"}


def test_groq_is_the_main_model_when_its_key_is_set() -> None:
    settings = validate_env({**BASE, "GROQ_API_KEY": "q"})
    assert settings.llm_model.startswith("groq:")
    assert settings.fallback_model.startswith("google_genai:")


def test_without_a_groq_key_gemini_is_the_main_model() -> None:
    assert validate_env(BASE).llm_model.startswith("google_genai:")


def test_an_explicit_model_setting_wins() -> None:
    settings = validate_env({**BASE, "GROQ_API_KEY": "q", "LLM_MODEL": "google_genai:x"})
    assert settings.llm_model == "google_genai:x"
