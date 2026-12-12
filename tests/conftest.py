"""Shared pytest setup.

- Live tests are skipped unless the run selects them with -m live.
- Outside live tests, real models and the real jobs API are blocked, so a test that
  forgets to patch something fails loudly instead of spending quota.
"""

from __future__ import annotations

import pytest

from scout import llm
from scout.tools import adzuna


def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    """Skip `live` tests by default so a normal run spends no API quota."""
    if "live" in (config.getoption("-m") or ""):
        return
    skip_live = pytest.mark.skip(reason="live test: run with -m live")
    for item in items:
        if "live" in item.keywords:
            item.add_marker(skip_live)


def _blocked(*_args, **_kwargs):
    raise RuntimeError("tests must not build real models or API clients; patch them")


@pytest.fixture(autouse=True)
def no_real_services(request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch) -> None:
    if "live" in request.keywords:
        return
    monkeypatch.setattr(llm, "_build", _blocked)
    monkeypatch.setattr(adzuna.AdzunaClient, "from_env", classmethod(_blocked))
    monkeypatch.setattr(adzuna, "_default_client", None)
