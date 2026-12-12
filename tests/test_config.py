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
