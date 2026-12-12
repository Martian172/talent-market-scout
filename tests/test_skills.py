"""Skill names: synonyms, fuzzy merging of spellings, and once-per-posting counts."""

from __future__ import annotations

import pytest

from scout.analysis.skills import canonical, count_skills, keyword_skills, merge_variants


@pytest.mark.parametrize(
    ("variant", "name"),
    [
        ("Postgres", "PostgreSQL"),
        ("postgresql", "PostgreSQL"),
        ("MS Excel", "Excel"),
        ("Microsoft Excel", "Excel"),
        ("PowerBI", "Power BI"),
        ("power bi", "Power BI"),
        ("JS", "JavaScript"),
        ("ML", "Machine Learning"),
        ("k8s", "Kubernetes"),
        ("  python  ", "Python"),
    ],
)
def test_synonyms_map_to_one_canonical_name(variant: str, name: str) -> None:
    assert canonical(variant) == name


def test_unknown_skills_keep_their_spelling_cleaned_up() -> None:
    assert canonical("  dbt   Cloud ") == "dbt Cloud"
    assert canonical("   ") is None


def test_near_duplicate_spellings_are_merged() -> None:
    mapping = merge_variants(["Tableau", "Tableu", "Scikit-learn", "scikit learn"])
    assert mapping["Tableu"] == mapping["Tableau"]
    assert mapping["scikit learn"] == mapping["Scikit-learn"]


@pytest.mark.parametrize(
    ("first", "second"),
    [
        ("Java", "JavaScript"),
        ("SQL", "MySQL"),
        ("R", "C"),
        ("Tableau", "Tableau Desktop"),
    ],
)
def test_different_skills_are_never_merged(first: str, second: str) -> None:
    mapping = merge_variants([first, second])
    assert mapping[first] != mapping[second]


def test_each_skill_counts_once_per_posting() -> None:
    skills = {
        "p1": ["Python", "python", "SQL", "Postgres", "PostgreSQL"],
        "p2": ["SQL", "Excel"],
        "p3": ["MS Excel", "sql"],
        "p4": [],
    }
    counts = {s.skill: s for s in count_skills(skills, total=4)}
    assert counts["SQL"].count == 3
    assert counts["SQL"].share == pytest.approx(3 / 4)
    assert counts["SQL"].posting_ids == ["p1", "p2", "p3"]
    assert counts["PostgreSQL"].count == 1  # Two spellings in one posting count once.
    assert counts["Python"].count == 1
    assert counts["Excel"].count == 2 and counts["Excel"].posting_ids == ["p2", "p3"]


def test_skills_are_ranked_by_count_then_name() -> None:
    skills = {"p1": ["Tableau", "SQL", "Excel"], "p2": ["SQL", "Excel"], "p3": ["SQL"]}
    ranked = [s.skill for s in count_skills(skills, total=3)]
    assert ranked == ["SQL", "Excel", "Tableau"]


def test_no_skills_or_no_postings_gives_an_empty_list() -> None:
    assert count_skills({}, total=0) == []
    assert count_skills({"p1": []}, total=1) == []


def test_keyword_skills_finds_known_skills_as_whole_words() -> None:
    text = "Strong SQL and Power BI; Python a plus. Postgres experience. Go-getter attitude."
    found = keyword_skills(text)
    assert {"SQL", "Power BI", "Python", "PostgreSQL"} <= set(found)
    assert "Go" not in found  # Ambiguous short words are not guessed from free text.
    assert "R" not in keyword_skills("R&D team in our Rotterdam office")
    assert len(found) == len(set(found))
