"""
prompt_builder.py
-----------------
Loads the adjudication prompt template and fills it with the candidate genres
(definition + representative anchors) for the LLM decision.
"""

from pathlib import Path

TEMPLATES_DIR = Path(__file__).parent / "templates"


def load_template(template_name: str) -> str:
    path = TEMPLATES_DIR / f"{template_name}.txt"
    if not path.exists():
        raise FileNotFoundError(f"Template not found: {path}")
    return path.read_text(encoding="utf-8")


def fill_template(template: str, **kwargs: str) -> str:
    """Fills placeholders without breaking on the literal JSON braces in the
    template's return-format line (written as {{ }} and restored to { })."""
    result = template
    for key, value in kwargs.items():
        result = result.replace("{" + key + "}", value)
    if "{{" in result or "}}" in result:
        result = result.replace("{{", "{").replace("}}", "}")
    return result


def build_candidates_with_anchors_block(candidates: list[dict]) -> str:
    """Renders each candidate genre with its definition and its most relevant
    anchors as evidence, for the adjudication prompt."""
    lines = []
    for i, c in enumerate(candidates, 1):
        entry = (
            f"OPTION {i}:\n"
            f"  broad_genre: {c['broad_genre']}\n"
            f"  broad_genre_definition: {c['broad_genre_definition']}\n"
            f"  specific_genre: {c['specific_genre']}\n"
            f"  specific_genre_definition: {c['specific_genre_definition']}\n"
            f"  Examples:"
        )
        for ex in c.get("selected_anchors", []):
            entry += f"\n    - {ex}"
        lines.append(entry)
    return "\n\n".join(lines)
