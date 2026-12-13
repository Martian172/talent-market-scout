"""The web UI's logic, kept free of Streamlit so it can be unit-tested.

app/streamlit_app.py only draws widgets and calls these functions. Here: turning form
fields into a HiringRequest, turning the answers typed at each pause into the resume
value the graph expects, reading the pause out of a state snapshot, wording each
node's progress line, and shaping the finished run's numbers for the page.
"""

from __future__ import annotations

import hashlib
import re
import secrets
from collections.abc import Iterable
from datetime import UTC, datetime
from typing import Any, NamedTuple

from pydantic import ValidationError

from scout.nodes.intake import DEFAULT_USER_ID
from scout.schemas import FilteredPosting, HiringRequest, MarketStats, Posting

# Each browser session may start this many runs: every run spends jobs-API calls and
# free-tier LLM requests, and a public link can be clicked by anyone.
MAX_RUNS_PER_SESSION = 5

SENIORITY_CHOICES = ("", "intern", "junior", "mid", "senior", "lead", "executive")
WORK_MODE_CHOICES = ("", "remote", "hybrid", "onsite")


class Example(NamedTuple):
    """A ready-made request the page offers, chosen to show a different path each."""

    role: str
    location: str
    shows: str

    @property
    def label(self) -> str:
        return f"{self.role} · {self.location}"


EXAMPLES = (
    Example("Data Analyst", "Bangalore", "A clear request: no questions, straight to the plan."),
    Example("Engineer", "Texas", "Vague: it asks which kind of engineer and which city."),
    Example("Nurse", "London", "Another country: pay is reported in GBP."),
    Example("Rust developer", "remote", "Remote: it asks which country to search."),
)

# The stages a run moves through, in the order the page shows them.
STEPS = ("Request", "Details", "Search plan", "Brief")

# The look of each outlook label: a tone for the colour, and a shape so the label
# never relies on colour alone.
OUTLOOK_LOOK = {
    "Favourable": ("good", "▲"),
    "Competitive": ("warn", "◆"),
    "Hard to fill": ("hard", "▼"),
}
CONFIDENCE_DOTS = {"High": "●●●", "Medium": "●●○", "Low": "●○○"}

# Why a fetched posting was left out: the label for the table, and the phrase for the
# one-line summary (singular, plural), in the order the checks run.
FILTER_REASONS = {
    "off_target_title": (
        "Different job title",
        ("posting", "postings"),
        "with a different job title",
    ),
    "duplicate": ("Duplicate", ("duplicate", "duplicates"), ""),
    "model_off_target": (
        "Judged a different role",
        ("posting", "postings"),
        "the model judged a different role",
    ),
}


def _blank_to_none(value: str | None) -> str | None:
    return (value or "").strip() or None


def raw_request(role: str, location: str) -> str:
    """The free-text form of the request, as the CLI would receive it (kept for logs)."""
    return ", ".join(part for part in ((role or "").strip(), (location or "").strip()) if part)


def form_request(
    role: str,
    location: str,
    seniority: str = "",
    work_mode: str = "",
    currency: str = "",
) -> tuple[HiringRequest | None, str | None]:
    """The form's fields as a HiringRequest, or (None, a message saying what is wrong).

    The form already separates the fields, so no LLM parse is needed: intake uses a
    request that is already in state. Country and currency defaults are still filled
    by intake, exactly as for the CLI.
    """
    if not (role or "").strip():
        return None, "Enter the role you are hiring for."
    try:
        request = HiringRequest(
            role=role.strip(),
            location=_blank_to_none(location),
            seniority=_blank_to_none(seniority),
            work_mode=_blank_to_none(work_mode),
            currency=(_blank_to_none(currency) or "").upper() or None,
        )
    except ValidationError as exc:
        first = exc.errors()[0]
        field = ".".join(str(p) for p in first["loc"])
        return None, f"{field}: {first['msg']}"
    return request, None


def pending_pause(snapshot: Any) -> dict | None:
    """The payload of the pause the run is waiting on, or None if it is not paused."""
    for interrupt in getattr(snapshot, "interrupts", ()) or ():
        if isinstance(interrupt.value, dict):
            return interrupt.value
    return None


def clarify_resume(payload: dict, typed: list[str]) -> dict:
    """The resume value for a clarify pause. A blank box means "use the default", as in
    the CLI, so the user can accept a suggestion with one click."""
    defaults = payload.get("defaults") or {}
    questions = payload.get("questions") or []
    answers = []
    for n, question in enumerate(questions):
        text = typed[n].strip() if n < len(typed) and typed[n] else ""
        answers.append(text or defaults.get(question, ""))
    return {"answers": answers}


def plan_resume(
    plan: dict,
    *,
    approve: bool,
    titles: str = "",
    where: str = "",
    max_days_old: int | None = None,
) -> dict:
    """The resume value for the plan review. Only fields the user really changed are
    sent, so an untouched box never overwrites the plan; review_plan validates the rest."""
    if approve:
        return {"action": "approve"}
    edits: dict[str, Any] = {}
    new_titles = [t.strip() for t in (titles or "").split(",") if t.strip()]
    if new_titles and new_titles != plan.get("title_variants"):
        edits["title_variants"] = new_titles
    new_where = (where or "").strip() or None
    if new_where != plan.get("where"):
        edits["where"] = new_where
    if max_days_old and max_days_old != plan.get("max_days_old"):
        edits["max_days_old"] = int(max_days_old)
    if not edits:
        return {"action": "approve"}
    return {"action": "edit", "plan": edits}


def progress_line(node: str, update: dict | None) -> str | None:
    """One readable line per finished step, or None for steps not worth showing."""
    update = update or {}
    errors = update.get("errors") or []
    note = f" ({len(errors)} issue{'s' if len(errors) != 1 else ''} noted)" if errors else ""
    if node == "intake":
        request = update.get("request")
        where = getattr(request, "location", None) or "no location"
        return f"Read the request: {getattr(request, 'role', None)}, {where}{note}"
    if node == "assess":
        clarity = update.get("clarity")
        clear = getattr(clarity, "is_clear", True)
        return ("The request is clear" if clear else "Some details need checking") + note
    if node == "apply_answers":
        return "Applied your answers" + note
    if node == "plan":
        plan = update.get("search_plan")
        titles = ", ".join(plan.title_variants) if plan else "nothing to search"
        return f"Planned the search: {titles}{note}"
    if node == "collect":
        return f"Collected {len(update.get('postings') or [])} relevant postings from the API{note}"
    if node == "broaden":
        return f"Too few postings; broadened the search (retry {update.get('fetch_attempt')})"
    if node == "analyse_batch":
        results = update.get("batch_results") or []
        count = sum(len(b.results) for b in results)
        return f"Analysed a batch of {count} postings{note}"
    if node == "aggregate":
        stats = update.get("stats")
        return f"Computed the statistics from {getattr(stats, 'relevant_postings', 0)} postings"
    if node == "write_brief":
        return "Wrote the brief" + note
    if node == "save_memory":
        return "Saved your preferences"
    return None


def current_step(pause: dict | None, has_brief: bool) -> int:
    """Index into STEPS of the stage the page is showing."""
    if pause and pause.get("kind") == "clarify":
        return 1
    if pause and pause.get("kind") == "plan_review":
        return 2
    return 3 if has_brief else 0


def freshness_buckets(stats: MarketStats) -> list[tuple[str, float]]:
    """Posting age as separate bands. The stats hold cumulative shares (last 7, 14, 30
    days); a bar chart of those would count the newest postings three times."""
    week = stats.share_last_7_days
    fortnight = max(stats.share_last_14_days - week, 0.0)
    month = max(stats.share_last_30_days - stats.share_last_14_days, 0.0)
    return [
        ("0–7 days", week),
        ("8–14 days", fortnight),
        ("15–30 days", month),
        ("Over 30 days", stats.share_older_than_30_days),
    ]


def short_money(currency: str, value: float) -> str:
    """A compact amount for a small tile: 1,275,000 -> 1.28M, 169,050 -> 169K."""
    if value >= 1_000_000:
        return f"{currency} {value / 1_000_000:.2f}M"
    if value >= 10_000:
        return f"{currency} {value / 1_000:.0f}K"
    return f"{currency} {value:,.0f}"


def _days_ago(created: datetime, now: datetime) -> int:
    if created.tzinfo is None:
        created = created.replace(tzinfo=UTC)
    return max((now - created).days, 0)


def _pay_as_posted(posting: Posting) -> str:
    """The posting's own pay figures, or a dash when none were disclosed. Adzuna's
    predicted salaries are not disclosed pay, so they show as a dash too."""
    if posting.salary_is_predicted or not (posting.salary_min or posting.salary_max):
        return "—"
    low, high = posting.salary_min or posting.salary_max, posting.salary_max or posting.salary_min
    return f"{low:,.0f}" if low == high else f"{low:,.0f} – {high:,.0f}"


def posting_rows(
    postings: Iterable[Posting], ids: Iterable[str], now: datetime | None = None
) -> list[dict[str, Any]]:
    """One table row per posting id, newest first, skipping ids with no posting."""
    now = now or datetime.now(UTC)
    by_id = {p.id: p for p in postings}
    rows = [
        {
            "Title": p.title,
            "Employer": p.company or "Not given",
            "Location": p.location or "Not given",
            "Posted": _days_ago(p.created, now),
            "Pay as posted": _pay_as_posted(p),
            "Link": p.url or None,
        }
        for p in (by_id[i] for i in dict.fromkeys(ids) if i in by_id)
    ]
    return sorted(rows, key=lambda row: row["Posted"])


def removal_counts(filtered: Iterable[FilteredPosting]) -> dict[str, int]:
    """How many postings each check left out, in check order, leaving out zeros."""
    counts = {reason: 0 for reason in FILTER_REASONS}
    for item in filtered:
        counts[item.reason] = counts.get(item.reason, 0) + 1
    return {reason: n for reason, n in counts.items() if n}


def removal_line(fetched: int, analysed: int, counts: dict[str, int]) -> str:
    """One sentence that explains the gap between postings fetched and analysed."""
    head = f"{fetched} fetched, {analysed} analysed."
    unexplained = fetched - analysed - sum(counts.values())
    if not counts and unexplained <= 0:
        return head + " Nothing was left out."
    parts = []
    for reason, n in counts.items():
        _, (one, many), tail = FILTER_REASONS[reason]
        parts.append(" ".join(part for part in (str(n), one if n == 1 else many, tail) if part))
    if unexplained > 0:  # Only if the record is incomplete, e.g. an older run's brief.
        parts.append(f"{unexplained} not itemised")
    return f"{head} Left out: {', '.join(parts)}."


def filtered_rows(filtered: Iterable[FilteredPosting]) -> list[dict[str, Any]]:
    """One table row per posting left out, grouped by reason in check order."""
    order = list(FILTER_REASONS)
    items = sorted(filtered, key=lambda f: order.index(f.reason) if f.reason in order else 99)
    return [
        {
            "Title": f.posting.title,
            "Why left out": FILTER_REASONS.get(f.reason, (f.reason,))[0],
            "Employer": f.posting.company or "Not given",
            "Link": f.posting.url or None,
            "Detail": f.detail,
        }
        for f in items
    ]


# --- Memory codes -------------------------------------------------------------------------
# A typed user id is a label anyone can type, so the web UI keys saved preferences by a
# random code instead. The code works like a password: whoever has it gets the
# preferences (currency, country, seniority; never searches). The Store only sees a hash.

_CODE_ALPHABET = "abcdefghijkmnpqrstuvwxyz23456789"  # No 0/o or 1/l: easy to copy by hand.
_CODE = re.compile(r"^scout-[a-z2-9]{4}-[a-z2-9]{4}$")
BAD_CODE = "A memory code looks like scout-abcd-efgh."


def new_memory_code() -> str:
    """A fresh code, e.g. scout-7fk3-q9p2: 8 characters from 32, about 10^12 codes."""
    part = lambda: "".join(secrets.choice(_CODE_ALPHABET) for _ in range(4))  # noqa: E731
    return f"scout-{part()}-{part()}"


def _clean(text: str | None) -> str:
    return re.sub(r"\s+", "", text or "").casefold()


def is_memory_code(text: str | None) -> bool:
    return bool(_CODE.match(_clean(text)))


def memory_user_id(code: str) -> str:
    """The Store key for a code: a hash, so the database file holds no usable codes."""
    return "code-" + hashlib.sha256(_clean(code).encode()).hexdigest()[:24]


# Adzuna's countries (see SUPPORTED_COUNTRIES), named for people rather than as codes.
COUNTRY_NAMES = {
    "at": "Austria", "au": "Australia", "be": "Belgium", "br": "Brazil", "ca": "Canada",
    "ch": "Switzerland", "de": "Germany", "es": "Spain", "fr": "France",
    "gb": "United Kingdom", "in": "India", "it": "Italy", "mx": "Mexico",
    "nl": "Netherlands", "nz": "New Zealand", "pl": "Poland", "sg": "Singapore",
    "us": "United States", "za": "South Africa",
}  # fmt: skip

_PREFERENCE_LABELS = (("currency", "Currency"), ("country_code", "Country"),
                      ("seniority", "Seniority"))  # fmt: skip


def describe_preferences(prefs: dict) -> list[tuple[str, str]]:
    """Saved preferences as (label, value) in a fixed order, for people to read."""
    rows = []
    for field, label in _PREFERENCE_LABELS:
        value = str(prefs.get(field) or "").strip()
        if not value:
            continue
        if field == "country_code":
            value = COUNTRY_NAMES.get(value.lower(), value.upper())
        elif field == "seniority":
            value = value.capitalize()
        else:
            value = value.upper()
        rows.append((label, value))
    return rows


def check_code(typed: str | None) -> tuple[str | None, str | None]:
    """(store user id, problem) for the "Check my preferences" button. A blank box
    is a problem too: without a code there is nothing to look up."""
    if not _clean(typed):
        return None, "Paste your memory code first."
    if not is_memory_code(typed):
        return None, BAD_CODE
    return memory_user_id(typed), None


def memory_choice(
    typed: str | None, remember: bool, session_code: str | None
) -> tuple[str, str | None, str | None]:
    """(user id for the run, code to keep and show, problem). With no code and
    "remember" off, the run is anonymous, and anonymous runs are never remembered."""
    if _clean(typed):
        if not is_memory_code(typed):
            return DEFAULT_USER_ID, None, BAD_CODE
        code = _clean(typed)
        return memory_user_id(code), code, None
    if remember:
        code = session_code if is_memory_code(session_code) else new_memory_code()
        return memory_user_id(code), code, None
    return DEFAULT_USER_ID, None, None
