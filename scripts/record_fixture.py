"""Record real Adzuna responses as test fixtures. Run it yourself: two live calls.

    python scripts/record_fixture.py

Saves the raw JSON to tests/fixtures/ so tests see the real field shapes without
spending quota. The cache is off, so the files are a fresh copy of what Adzuna returns.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

from scout.config import load_env, validate_env
from scout.tools.adzuna import AdzunaClient, AdzunaError

FIXTURES = Path(__file__).resolve().parent.parent / "tests" / "fixtures"

# (file name, country, what, where)
REQUESTS = [
    ("adzuna_in_data_analyst_bangalore.json", "in", "data analyst", "Bangalore"),
    ("adzuna_us_software_engineer_austin.json", "us", "software engineer", "Austin"),
]


def main() -> int:
    load_env()
    settings = validate_env()
    secrets = (settings.adzuna_app_id, settings.adzuna_app_key)
    FIXTURES.mkdir(parents=True, exist_ok=True)
    with AdzunaClient(
        settings.adzuna_app_id, settings.adzuna_app_key, cache_dir=None, max_calls=6
    ) as client:
        for name, country, what, where in REQUESTS:
            try:
                data, _ = client.fetch_raw(country, what, where)
            except AdzunaError as exc:
                print(f"FAILED {name}: {exc}")
                return 1
            text = json.dumps(data, indent=2, ensure_ascii=False)
            # Fixtures are committed, so refuse to save anything holding a credential.
            if any(secret and secret in text for secret in secrets):
                print(f"NOT SAVED {name}: the response contains a credential.")
                return 1
            (FIXTURES / name).write_text(text + "\n", encoding="utf-8")
            results = data.get("results") or []
            print(
                f"saved tests/fixtures/{name}: {len(results)} postings, count={data.get('count')}"
            )
            # Field names only (never values) where the client removed a credential.
            scrubbed = sorted({k for r in results for k, v in r.items() if "***" in json.dumps(v)})
            print(f"  credentials removed from fields: {scrubbed or 'none'}")
    print(f"Adzuna calls used: {client.calls_made}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
