"""
anchor_generator.py
-------------------
Generates short, diverse Arabic "anchor" texts for each genre from its
definition. Diversity is the point: explicit and implicit examples across MSA
and dialect let genres that are recognized by purpose/register (not obvious
keywords) match reliably instead of drifting to a lexically closer genre.

Anchors are cached to disk under a filename derived from the input definitions
file, and are never regenerated when the cache already exists.
"""

import json
import re
from pathlib import Path

import numpy as np

from ..utils.data_loader import load_json, save_json
from ..utils.llm_client import LLMCaller
from ..utils.logger import get_logger

logger = get_logger(__name__)


def _strip_fences(raw: str) -> str:
    return raw.strip().removeprefix("```json").removeprefix("```").removesuffix("```").strip()


_DIALECT_AUTHENTICITY_NOTE = """
- if the genre definition specifies a particular dialect, regional variety,
  register, or sociolect of Arabic (e.g. a named dialect), the texts must
  authentically use THAT variety's own distinctive function words, pronouns,
  verb conjugations, and idiomatic expressions throughout the whole text —
  not Modern Standard Arabic with a single topical or geographic word swapped
  in. A reader fluent in Arabic dialects should recognize the variety from
  the language itself, without needing any named place or topic as a hint."""

# إشارات (في اسم/تعريف النوع) إن النوع يُكتب بتسجيل غير رسمي/لهجي — عندها فقط
# نسمح بالعامية. غير كذا النوع رسمي (وظائف، قانون، تفسير، قرآن، موسوعات، كتب
# مدرسية، أوصاف كتب...) فنُلزم الفصحى — قبل هذا كان البرومبت يحقن أمثلة عامية
# بكل الأنواع، فيلوّث anchors الأنواع الرسمية (مثل إعلان وظيفة بالعامية).
# مطابقة بحدود الكلمة (\b) لتجنّب إيجابيات كاذبة عبر السلاسل الجزئية — مثل
# "comment" داخل "social commentary" (كان يصنّف msa_poetry خطأً كغير رسمي).
_INFORMAL_REGISTER_RE = re.compile(
    r"\b("
    r"dialects?|colloquial|informal|conversational|spoken|slang|vernacular|"
    r"social[\s-]?media|tweets?|twitter|comments?|reviews?|songs?|lyrics?|"
    r"chats?|posts?|casual"
    r")\b"
)

_REGISTER_NOTE_INFORMAL = (
    "Generate the texts as if written by DIFFERENT everyday author personas "
    "(e.g. casual social-media user, community member, everyday storyteller), "
    "and vary the register between MSA and AUTHENTIC informal/colloquial Arabic "
    "the way this genre is actually written."
)
_REGISTER_NOTE_FORMAL = (
    "This genre is written in a FORMAL register. Write ALL texts in Modern "
    "Standard Arabic (فصحى) with the professional/formal tone the genre requires "
    "— do NOT use colloquial dialect, chat style, or casual social-media "
    "phrasing. Vary the author perspective (e.g. institution, official, "
    "specialist) but keep the register formal throughout."
)


def _register_note(definition: dict) -> str:
    """يختار تعليمة التسجيل حسب التعريف: عامي مسموح فقط لو التعريف/الاسم يشير
    لنوع غير رسمي/لهجي؛ وإلا نُلزم الفصحى (تجنّب تلويث anchors الأنواع الرسمية)."""
    haystack = (
        f"{definition.get('specific_genre', '')} "
        f"{definition.get('specific_genre_definition', '')} "
        f"{definition.get('broad_genre', '')}"
    ).lower()
    is_informal = bool(_INFORMAL_REGISTER_RE.search(haystack))
    return _REGISTER_NOTE_INFORMAL if is_informal else _REGISTER_NOTE_FORMAL


_PERSONA_PROMPT = """You are an expert Arabic writer. Generate {n} short, realistic Arabic texts
(1-3 sentences each) that are clear examples of the genre defined below.

Genre: {specific_genre} (broad category: {broad_genre})
Broad definition: {broad_genre_definition}
Genre definition: {specific_genre_definition}

{register_note}
Vary length and subtopic across the texts. At least 4 texts must be IMPLICIT:
the genre recognizable from purpose/register/framing alone, without its most
characteristic vocabulary.
{dialect_note}

Return ONLY a JSON array of {n} strings. No commentary, no markdown fences."""

_BOUNDARY_PROMPT = """You are an expert Arabic writer. Generate {n} short Arabic texts that clearly
belong to genre G but sit CLOSE to the boundary with genre N: they may share
surface style or vocabulary with N, yet their subject matter and communicative
purpose unambiguously match G's definition. These are hard positive examples.

Genre G: {specific_genre} (broad category: {broad_genre})
G's definition: {specific_genre_definition}

Genre N (the nearby/confusable genre, for contrast only — texts must still belong to G): {neighbor_genre}
N's definition: {neighbor_definition}
{dialect_note}

Return ONLY a JSON array of {n} strings. No commentary, no markdown fences."""

_QA_PROMPT = """You are reviewing the quality of Arabic example texts ("anchors") generated for one
genre in a classification taxonomy. Below are ALL candidate genre definitions, then a list of
anchors assigned to ONE specific genre. For each anchor, decide whether it truly best fits its
assigned genre, or whether it actually fits a DIFFERENT genre in the list better.

## All Genre Definitions:
{all_definitions_block}

## Assigned Genre: {specific_genre}
## Anchors to review (indexed from 0):
{anchors_block}

Return ONLY a JSON array of {n} booleans, same order as the anchors above:
true = correctly fits the assigned genre, keep it.
false = actually fits a different genre better, should be dropped.
No commentary, no markdown fences."""


def _call_for_json(caller: LLMCaller, prompt: str, expected_type=str, context: str = "") -> list | None:
    """يستدعي الـLLM ويحاول يستخرج مصفوفة JSON من نوع محدد. يحاول مرتين،
    يرجع None عند الفشل النهائي — أبداً ما يرمي استثناء."""
    for attempt in range(2):
        try:
            raw = caller.complete(prompt, max_tokens=2048, temperature=0.7)
            raw = _strip_fences(raw)
            parsed = json.loads(raw)
            if isinstance(parsed, list) and parsed and all(isinstance(x, expected_type) for x in parsed):
                return parsed
            logger.warning(f"{context}: malformed JSON shape (attempt {attempt + 1}/2)")
        except json.JSONDecodeError as e:
            logger.warning(f"{context}: parse failed (attempt {attempt + 1}/2): {e}")
        except Exception as e:
            logger.warning(f"{context}: API call failed (attempt {attempt + 1}/2): {e}")
    return None


def _find_nearest_genre(definitions: list[dict], embedder) -> dict[str, str]:
    """لكل نوع، أقرب نوع ثاني بتشابه التعريفات فقط — محلي بالكامل، بدون أي
    استدعاء API. يُستخدم لتوليد anchors حدّية (boundary) مستهدفة فعلياً."""
    texts = [f"{d['specific_genre']}. {d['specific_genre_definition']}" for d in definitions]
    names = [d["specific_genre"] for d in definitions]
    embeddings = embedder.encode(texts, show_progress=False)
    sims = embeddings @ embeddings.T

    nearest = {}
    for i, name in enumerate(names):
        best_j, best_sim = None, -1.0
        for j in range(len(names)):
            if i == j:
                continue
            if sims[i][j] > best_sim:
                best_sim, best_j = float(sims[i][j]), j
        nearest[name] = names[best_j]
    return nearest


# ملاحظة (2026-07-30): أُزيلت _BOUNDARY_NEIGHBOR_OVERRIDES — كانت أزواج خلط
# مكتوبة بأسماء أنواع dev الحرفية (Advice↔Motivational، Religious↔Analytical)،
# موثّقة كخطر overfitting بلا دليل تعميم. كانت خاملة أصلاً على test (أسماء
# أنواعه ما تطابق المفاتيح)، فإزالتها لا تغيّر أي تسليم — بس تخلي اختيار جار
# الـboundary يعتمد كلياً على أقرب جار بالـembedding (السلوك النظيف المُعمَّم).
def _resolve_boundary_neighbor(
    genre: str,
    nearest: dict[str, str],
    defs_by_specific: dict[str, dict],
) -> str:
    """يختار جار boundary = أقرب نوع بالتعريفات (بالـembedding)، بدون أي
    override مكتوب بأسماء أنواع dev."""
    candidate = nearest.get(genre)
    if candidate and candidate in defs_by_specific:
        return candidate
    others = [g for g in defs_by_specific if g != genre]
    return others[0] if others else genre


def _generate_persona(caller: LLMCaller, definition: dict, n: int) -> list[str] | None:
    prompt = _PERSONA_PROMPT.format(
        n=n,
        specific_genre=definition["specific_genre"],
        broad_genre=definition["broad_genre"],
        broad_genre_definition=definition["broad_genre_definition"],
        specific_genre_definition=definition["specific_genre_definition"],
        register_note=_register_note(definition),
        dialect_note=_DIALECT_AUTHENTICITY_NOTE,
    )
    return _call_for_json(caller, prompt, str, f"Persona anchors for '{definition['specific_genre']}'")


def _generate_boundary(
    caller: LLMCaller, definition: dict, neighbor_definition: dict, n: int
) -> list[str] | None:
    prompt = _BOUNDARY_PROMPT.format(
        n=n,
        specific_genre=definition["specific_genre"],
        broad_genre=definition["broad_genre"],
        specific_genre_definition=definition["specific_genre_definition"],
        neighbor_genre=neighbor_definition["specific_genre"],
        neighbor_definition=neighbor_definition["specific_genre_definition"],
        dialect_note=_DIALECT_AUTHENTICITY_NOTE,
    )
    return _call_for_json(caller, prompt, str, f"Boundary anchors for '{definition['specific_genre']}'")


def _qa_filter(
    caller: LLMCaller, definition: dict, anchors: list[str], all_definitions: list[dict]
) -> tuple[list[str], int]:
    """يسأل الـLLM يراجع anchors نوع معيّن مقابل كل التعريفات، ويسقط أي واحد
    يناسب نوع ثاني أفضل. عند فشل الفحص نفسه، يحتفظ بكل الـanchors كما هي
    (fallback آمن، أبداً ما يرمي استثناء ولا يفرّغ القائمة بالغلط)."""
    all_defs_block = "\n".join(
        f"- {d['specific_genre']}: {d['specific_genre_definition']}" for d in all_definitions
    )
    anchors_block = "\n".join(f"{i}. {a}" for i, a in enumerate(anchors))
    prompt = _QA_PROMPT.format(
        all_definitions_block=all_defs_block,
        specific_genre=definition["specific_genre"],
        anchors_block=anchors_block,
        n=len(anchors),
    )
    flags = _call_for_json(caller, prompt, bool, f"QA for '{definition['specific_genre']}'")
    if flags is None or len(flags) != len(anchors):
        logger.warning(
            f"QA check unavailable/mismatched for '{definition['specific_genre']}' — keeping all anchors"
        )
        return anchors, 0

    kept = [a for a, keep in zip(anchors, flags) if keep]
    dropped = len(anchors) - len(kept)
    return kept, dropped


def generate_anchors_v2(
    definitions_path: str | Path,
    embedder,
    cache_dir: str | Path = "data/definitions/anchors",
    n_persona: int = 12,
    n_boundary: int = 12,
    qa_pass: bool = True,
    model: str = "gpt-4o",
    provider: str = "openai_compatible",
    base_url: str | None = None,
    api_key_env: str | None = "OPENAI_API_KEY",
    cache_version: int = 3,
) -> dict[str, list[str]]:
    """Builds the anchor bank for every genre: persona anchors (diverse author
    role, register, dialect, length, subtopic, with implicit examples) plus
    boundary anchors (hard positives near a confusable neighbor genre), then a
    quality-control pass that drops anchors fitting a sibling genre better.

    Returns {specific_genre: [anchor texts]} and caches the result to
    ``{cache_dir}/{definitions_stem}.anchors.v{cache_version}.json``. If that
    cache exists it is loaded as-is (no generation)."""
    definitions_path = Path(definitions_path)
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_path = cache_dir / f"{definitions_path.stem}.anchors.v{cache_version}.json"

    if cache_path.exists():
        cached = load_json(cache_path)
        if cached.get("version") == cache_version:
            logger.info(f"Using cached v{cache_version} anchors → {cache_path}")
            return {g: e["anchors"] for g, e in cached["genres"].items()}
        logger.info(f"Cached anchors at {cache_path} are stale (version mismatch) — regenerating.")

    definitions = load_json(definitions_path)
    defs_by_specific = {d["specific_genre"]: d for d in definitions}
    caller = LLMCaller(provider=provider, model=model, base_url=base_url, api_key_env=api_key_env)

    nearest = _find_nearest_genre(definitions, embedder)

    result: dict[str, list[str]] = {}
    qa_dropped_counts: dict[str, int] = {}

    for d in definitions:
        genre = d["specific_genre"]

        persona_anchors = _generate_persona(caller, d, n_persona) or []
        neighbor_name = (
            _resolve_boundary_neighbor(genre, nearest, defs_by_specific)
            if cache_version >= 3
            else nearest[genre]
        )
        neighbor_def = defs_by_specific[neighbor_name]
        boundary_anchors = _generate_boundary(caller, d, neighbor_def, n_boundary) or []

        combined = persona_anchors + boundary_anchors
        if not combined:
            combined = [d["specific_genre_definition"]]

        if qa_pass and len(combined) > 1:
            combined, n_dropped = _qa_filter(caller, d, combined, definitions)
            qa_dropped_counts[genre] = n_dropped
            if not combined:
                combined = [d["specific_genre_definition"]]
        else:
            qa_dropped_counts[genre] = 0

        result[genre] = combined
        logger.info(
            f"'{genre}': {len(persona_anchors)} persona + {len(boundary_anchors)} boundary "
            f"→ {len(combined)} kept after QA (boundary neighbor: {neighbor_name}, "
            f"dropped: {qa_dropped_counts[genre]})"
        )

    cache_out = {
        "version": cache_version,
        "genres": {
            g: {"broad_genre": defs_by_specific[g]["broad_genre"], "anchors": texts}
            for g, texts in result.items()
        },
    }
    save_json(cache_path, cache_out)
    logger.info(
        f"v{cache_version} anchors saved → {cache_path} "
        f"({sum(len(v) for v in result.values())} total, QA dropped: {qa_dropped_counts})"
    )
    return result
