---
name: phase-done
description: Finish a build phase - lint, test, check against the spec, and commit.
---
1. Run `ruff check . --fix && ruff format .` and `pytest -q`. Fix failures and rerun.
   Never skip, delete or weaken tests.
2. Compare this phase's work with the matching sections of `.private/build_plan.md` and
   `.private/assessment.md`. List any gap.
3. Check `git status`: `.env`, `.private/`, PDFs and caches must not be staged.
4. Commit with a conventional message (feat:, fix:, test:, docs:, chore:) saying what and why.
5. Reply with: tests passed, files changed, gaps left, commit hash.
