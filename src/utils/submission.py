"""
submission.py
-------------
توليد ملفات التسليم بالشكل المطلوب من CodaBench.
"""

from pathlib import Path
from .data_loader import save_json


def build_submission(predictions: list[dict]) -> list[dict]:
    """
    يأخذ قائمة predictions الكاملة ويرجع
    فقط الحقول المطلوبة: id, broad_genre, specific_genre
    """
    return [
        {
            "id": p["id"],
            "broad_genre": p["predicted_broad_genre"],
            "specific_genre": p["predicted_specific_genre"],
        }
        for p in predictions
    ]


def save_submission(predictions: list[dict], path: str | Path) -> None:
    submission = build_submission(predictions)
    save_json(path, submission)
    print(f"✅ Submission saved → {path} ({len(submission)} predictions)")
