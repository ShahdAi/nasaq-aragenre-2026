"""
data_loader.py
--------------
تحميل وتحضير بيانات AraGenre من ملفات JSON.
"""

import json
from pathlib import Path
from typing import Any


def load_json(path: str | Path) -> Any:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def save_json(path: str | Path, data: Any, indent: int = 2) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=indent)


def load_jsonl(path: str | Path) -> list[dict]:
    records = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


def save_jsonl(path: str | Path, records: list[dict]) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def load_texts(path: str | Path) -> list[dict]:
    """يحمّل ملف النصوص ويرجع قائمة من {id, text}"""
    return load_json(path)


def load_gold(path: str | Path) -> dict[str, dict]:
    """يحمّل ملف الإجابات الصحيحة ويرجع dict مفتاحه id"""
    gold = load_json(path)
    return {row["id"]: row for row in gold}


def load_definitions(path: str | Path) -> list[dict]:
    """يحمّل تعريفات الأنواع"""
    return load_json(path)


def merge_texts_and_gold(
    texts: list[dict],
    gold: dict[str, dict],
) -> list[dict]:
    """يدمج النصوص مع تصنيفاتها الصحيحة"""
    merged = []
    for row in texts:
        gid = row["id"]
        if gid in gold:
            merged.append({
                "id": gid,
                "text": row["text"],
                "broad_genre": gold[gid]["broad_genre"],
                "specific_genre": gold[gid]["specific_genre"],
            })
    return merged


def texts_to_records(texts: list[dict]) -> list[dict]:
    """يحوّل ملف نصوص بدون gold (مثل test) إلى records للتصنيف."""
    return [
        {
            "id": row["id"],
            "text": row["text"],
            "broad_genre": "",
            "specific_genre": "",
        }
        for row in texts
    ]


def load_split_records(paths: dict, split: str) -> tuple[list[dict], bool]:
    """
    يحمّل records لـ split معيّن.

    dev/train: نصوص + gold labels.
    test: نصوص فقط — {"id": "...", "text": "..."} بدون broad/specific.

    يرجع (records, has_gold).
    """
    if split == "test":
        texts_path = paths["data"]["test"]["texts"]
        texts = load_texts(texts_path)
        return texts_to_records(texts), False

    texts_path = paths["data"]["raw"][f"{split}_texts"]
    gold_path = paths["data"]["raw"][f"{split}_gold"]
    texts = load_texts(texts_path)
    gold = load_gold(gold_path)
    return merge_texts_and_gold(texts, gold), True


def load_split_definitions(paths: dict, split: str) -> list[dict]:
    """يحمّل تعريفات الأنواع لـ split (test له مسار منفصل)."""
    if split == "test":
        return load_definitions(paths["data"]["test"]["definitions"])
    return load_definitions(paths["data"]["definitions"][split])
