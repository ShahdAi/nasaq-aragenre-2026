"""
json_parse.py
-------------
استخراج JSON من ردود LLM — greedy parsing + دعم markdown fences.
"""

import json
import re


def _normalize_doubled_braces(text: str) -> str:
    """Some prompts show {{ }} (str.format escapes); models copy them literally."""
    if "{{" not in text and "}}" not in text:
        return text
    return text.replace("{{", "{").replace("}}", "}")


def parse_llm_json(raw: str) -> dict | None:
    """يستخرج أول JSON object من رد LLM."""
    if not raw:
        return None

    text = _normalize_doubled_braces(raw.strip())
    if text.startswith("```"):
        parts = text.split("```")
        if len(parts) >= 2:
            text = parts[1]
            if text.startswith("json"):
                text = text[4:]
            text = text.strip()

    try:
        parsed = json.loads(text)
        if isinstance(parsed, dict):
            return parsed
    except json.JSONDecodeError:
        pass

    match = re.search(r"\{.*\}", text, re.DOTALL)
    if match:
        try:
            parsed = json.loads(match.group(0))
            if isinstance(parsed, dict):
                return parsed
        except json.JSONDecodeError:
            pass

    return None
