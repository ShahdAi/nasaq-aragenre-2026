"""
base_classifier.py
------------------
Abstract base class — كل classifier يرث منه ويطبق predict().
"""

from abc import ABC, abstractmethod


class BaseClassifier(ABC):

    @abstractmethod
    def predict(self, text: str, definitions: list[dict], examples: list[dict]) -> dict:
        """
        يرجع:
        {
            "broad_genre": str,
            "specific_genre": str,
        }
        """
        ...

    def predict_batch(
        self,
        records: list[dict],
        definitions: list[dict],
        retriever=None,
        top_k: int = 3,
    ) -> list[dict]:
        """
        يصنّف قائمة نصوص ويرجع predictions كاملة مع gold labels.
        """
        results = []
        for i, row in enumerate(records):
            examples = retriever.retrieve(row["text"], top_k=top_k) if retriever else []
            prediction = self.predict(row["text"], definitions, examples)

            results.append({
                "id":   row["id"],
                "text": row["text"],

                "gold_broad_genre":      row.get("broad_genre", ""),
                "predicted_broad_genre": prediction["broad_genre"],

                "gold_specific_genre":      row.get("specific_genre", ""),
                "predicted_specific_genre": prediction["specific_genre"],
            })

            print(
                f"[{i+1}/{len(records)}] "
                f"Gold: {row.get('specific_genre','')} | "
                f"Pred: {prediction['specific_genre']}"
            )

        return results
