"""Skill synonym merging and once-per-posting skill counts.

The LLM lists skills as each posting spells them; this module decides which spellings
are the same skill, so "Postgres" and "PostgreSQL" are one row in the brief.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping

from rapidfuzz import fuzz

from scout.config import SKILL_MERGE_MIN_CHARS, SKILL_MERGE_THRESHOLD
from scout.schemas import SkillCount

# Canonical name -> other spellings. Lookups ignore case and spacing.
_CANONICAL: dict[str, tuple[str, ...]] = {
    "SQL": ("sql", "structured query language"),
    "PostgreSQL": ("postgres", "postgresql", "postgre sql", "psql"),
    "MySQL": ("mysql", "my sql"),
    "Microsoft SQL Server": ("sql server", "mssql", "ms sql", "ms sql server"),
    "Oracle": ("oracle", "oracle db", "oracle database"),
    "MongoDB": ("mongodb", "mongo"),
    "Excel": ("excel", "ms excel", "microsoft excel", "advanced excel"),
    "Power BI": ("power bi", "powerbi", "ms power bi", "microsoft power bi"),
    "Tableau": ("tableau",),
    "Looker": ("looker", "looker studio", "google data studio"),
    "Python": ("python", "python3", "python 3"),
    "R": ("r", "r programming", "r language"),
    "Java": ("java", "core java"),
    "JavaScript": ("javascript", "js", "java script", "ecmascript"),
    "TypeScript": ("typescript", "ts"),
    "C": ("c", "c language"),
    "C++": ("c++", "cpp"),
    "C#": ("c#", "csharp", "c sharp"),
    "Go": ("go", "golang"),
    "Node.js": ("node.js", "nodejs", "node"),
    "React": ("react", "react.js", "reactjs"),
    "Pandas": ("pandas",),
    "NumPy": ("numpy",),
    "Scikit-learn": ("scikit-learn", "sklearn", "scikit learn"),
    "Spark": ("spark", "apache spark", "pyspark"),
    "Hadoop": ("hadoop", "apache hadoop"),
    "Airflow": ("airflow", "apache airflow"),
    "Kafka": ("kafka", "apache kafka"),
    "Snowflake": ("snowflake",),
    "Databricks": ("databricks",),
    "dbt": ("dbt", "data build tool"),
    "ETL": ("etl", "elt", "etl pipelines"),
    "Machine Learning": ("machine learning", "ml"),
    "Deep Learning": ("deep learning", "dl"),
    "Artificial Intelligence": ("artificial intelligence", "ai"),
    "Natural Language Processing": ("natural language processing", "nlp"),
    "Statistics": ("statistics", "statistical analysis"),
    "Data Visualization": ("data visualization", "data visualisation", "dataviz"),
    "AWS": ("aws", "amazon web services"),
    "Azure": ("azure", "microsoft azure"),
    "GCP": ("gcp", "google cloud", "google cloud platform"),
    "Docker": ("docker",),
    "Kubernetes": ("kubernetes", "k8s"),
    "Git": ("git", "github", "gitlab"),
    "Linux": ("linux", "unix"),
    "REST APIs": ("rest", "rest api", "rest apis", "restful apis"),
    "Agile": ("agile", "scrum"),
    "Communication": ("communication", "communication skills"),
}


def _key(text: str) -> str:
    """Case and spacing do not make a different skill."""
    return " ".join(text.casefold().split())


SYNONYMS: dict[str, str] = {
    _key(variant): name for name, variants in _CANONICAL.items() for variant in variants
}
# Short or common words that mean something else in free text ("Go-getter", "R&D",
# "AI-first company"); the keyword fallback never guesses these.
_KEYWORD_SKIP = {"r", "c", "go", "node", "ts", "dl", "ai", "rest", "ml", "agile", "git"}
_KEYWORD_PATTERNS: list[tuple[re.Pattern[str], str]] = [
    (re.compile(rf"(?<![\w+#]){re.escape(variant)}(?![\w+#])", re.IGNORECASE), name)
    for variant, name in sorted(SYNONYMS.items(), key=lambda kv: -len(kv[0]))
    if variant not in _KEYWORD_SKIP
]


def canonical(skill: str) -> str | None:
    """The canonical name of a skill; unknown skills keep their own tidy spelling."""
    cleaned = " ".join(skill.split())
    if not cleaned:
        return None
    return SYNONYMS.get(_key(cleaned), cleaned)


def _squash(name: str) -> str:
    """Letters and digits only, for fuzzy comparison: "Scikit-learn" == "scikit learn"."""
    return re.sub(r"[^0-9a-z+#]", "", name.casefold())


def merge_variants(names: Iterable[str], threshold: int = SKILL_MERGE_THRESHOLD) -> dict[str, str]:
    """Map every name to one representative, merging spellings that are nearly the same.

    Short names are never fuzzy-merged: "R" and "C", or "SQL" and "MySQL", differ by a
    letter or two but are different skills. Names are taken in order, so the first
    spelling seen becomes the one shown.
    """
    mapping: dict[str, str] = {}
    representatives: list[tuple[str, str]] = []  # (squashed, shown name)
    for name in names:
        if name in mapping:
            continue
        squashed = _squash(name)
        match = next(
            (
                shown
                for other, shown in representatives
                if other == squashed
                or (
                    min(len(other), len(squashed)) >= SKILL_MERGE_MIN_CHARS
                    and fuzz.ratio(other, squashed) >= threshold
                )
            ),
            None,
        )
        if match is None:
            representatives.append((squashed, name))
            match = name
        mapping[name] = match
    return mapping


def count_skills(skills_by_posting: Mapping[str, Iterable[str]], total: int) -> list[SkillCount]:
    """Rank skills by how many postings ask for them; each posting counts a skill once."""
    if total <= 0:
        return []
    per_posting = {
        pid: [name for name in (canonical(s) for s in skills) if name]
        for pid, skills in skills_by_posting.items()
    }
    mapping = merge_variants(name for names in per_posting.values() for name in names)
    ids_by_skill: dict[str, list[str]] = {}
    for pid, names in per_posting.items():
        for skill in dict.fromkeys(mapping[name] for name in names):  # Once per posting.
            ids_by_skill.setdefault(skill, []).append(pid)
    ranked = sorted(ids_by_skill.items(), key=lambda item: (-len(item[1]), item[0].casefold()))
    return [
        SkillCount(skill=skill, count=len(ids), share=len(ids) / total, posting_ids=ids)
        for skill, ids in ranked
    ]


def keyword_skills(text: str) -> list[str]:
    """Known skills named in the text, for when the batch model is unavailable."""
    found: dict[str, None] = {}
    for pattern, name in _KEYWORD_PATTERNS:
        if pattern.search(text or ""):
            found[name] = None
    return list(found)
