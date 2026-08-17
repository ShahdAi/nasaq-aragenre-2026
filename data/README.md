# Data

This folder holds the inputs SynAnchor reads at run time. Large raw corpora are
**not** committed (see `.gitignore`); place them here yourself.

## What ships in the repo
- `anchors/test_genre_definitions.anchors.v4.json` — the pre-generated anchor
  cache for the official AraGenre 2026 test definitions. With this file present,
  `run_synanchor.py` reproduces the 0.6006 result without regenerating anchors.

## What you provide
Place two JSON files here (or anywhere; pass their paths on the command line):

1. **Genre definitions** — a list of objects, each with:
   ```json
   {
     "broad_genre": "Informative",
     "broad_genre_definition": "…",
     "specific_genre": "sales_jobs",
     "specific_genre_definition": "…"
   }
   ```
2. **Texts** — a list of `{"id": "...", "text": "..."}` to classify.

## Anchor cache naming
Anchors are cached as `anchors/<definitions-stem>.anchors.v<version>.json`. The
shipped cache matches a definitions file named `test_genre_definitions.json`. If
you rename your definitions file or change its genres, the cache is regenerated
automatically on the first run (requires `OPENAI_API_KEY`).
