"""collect: take the postings the tool just returned, keep the relevant ones.

The tool gives the model a short summary and gives us the full postings as the
message's artifact. collect reads only the newest tool results, filters by title,
and hands the rest to the dedupe reducer on `postings`.
"""

from __future__ import annotations

import re

from rapidfuzz import fuzz

from scout.config import TITLE_MATCH_THRESHOLD
from scout.nodes.search_agent import last_tool_messages
from scout.schemas import Posting
from scout.state import ScoutState

# Each word of a title variant must appear in the posting title at least this closely,
# so "analysts" matches "analyst" but "analytics" does not.
WORD_MATCH_THRESHOLD = 85
_WORD = re.compile(r"[a-z0-9+#]+")


def _singular(word: str) -> str:
    """ "analysts" -> "analyst", so plural titles compare like singular ones. Simple on
    purpose: "analytics" stays different from "analyst"."""
    if len(word) > 3 and word.endswith("s") and not word.endswith("ss"):
        return word[:-1]
    return word


def _words(text: str) -> list[str]:
    return [_singular(word) for word in _WORD.findall(text.casefold())]


def is_relevant(title: str, variants: list[str], threshold: int = TITLE_MATCH_THRESHOLD) -> bool:
    """True if the posting title is the same job as one of the title variants.

    Two tests, both needed:
    - rapidfuzz token_set_ratio >= threshold: the titles share their words;
    - every word of the variant is in the title. token_set_ratio alone scores a bare
      "Analyst" as 100 against "data analyst" (all its words are shared), so without
      this check any analyst job would count.
    """
    title_words = _words(title)
    if not title_words:
        return False
    title_text = " ".join(title_words)
    for variant in variants:
        variant_words = _words(variant)
        if not variant_words:
            continue
        if fuzz.token_set_ratio(title_text, " ".join(variant_words)) < threshold:
            continue
        if all(
            max(fuzz.ratio(word, candidate) for candidate in title_words) >= WORD_MATCH_THRESHOLD
            for word in variant_words
        ):
            return True
    return False


def _postings_in(artifact: object) -> list[Posting]:
    """The artifact is a list of Posting; accept dicts too, in case it was serialised."""
    if not isinstance(artifact, list):
        return []
    postings = []
    for item in artifact:
        if isinstance(item, Posting):
            postings.append(item)
        elif isinstance(item, dict):
            try:
                postings.append(Posting.model_validate(item))
            except ValueError:
                continue
    return postings


def collect(state: ScoutState) -> dict:
    """Read the newest tool results: keep relevant postings, count calls, record errors."""
    plan = state["search_plan"]
    results = last_tool_messages(state.get("messages") or [])
    kept: list[Posting] = []
    fetched = 0
    errors: list[str] = []
    stopped = state.get("search_stopped", "")
    for message in results:
        text = str(message.content)
        if text.startswith("ERROR:"):
            errors.append(f"search_jobs: {text.removeprefix('ERROR:').strip()}")
        if isinstance(message.artifact, dict) and message.artifact.get("stop"):
            stopped = stopped or str(message.artifact["stop"])
        postings = _postings_in(message.artifact)
        fetched += len(postings)
        kept += [p for p in postings if is_relevant(p.title, plan.title_variants)]
    return {
        "postings": kept,  # The dedupe reducer drops repeats across calls and rounds.
        "api_calls": state.get("api_calls", 0) + len(results),
        "fetched_count": state.get("fetched_count", 0) + fetched,
        "errors": errors,
        "search_stopped": stopped,
    }
