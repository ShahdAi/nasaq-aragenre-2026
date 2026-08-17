"""
anchor_knn_classifier.py
------------------------
Flat anchor k-NN classifier. Each genre is represented by a set of short,
diverse Arabic anchor texts rather than a single long definition. A genre's
score for an input is the mean of its top-``knn_k`` anchor similarities. When the
top two genres are clearly separated, the label is accepted locally with no API
call; otherwise an LLM decides among the top ``top_n_for_llm`` candidates, each
shown with its three nearest anchors as evidence.
"""

import json
import re
from collections import defaultdict

import numpy as np

from .base_classifier import BaseClassifier
from ..prompts.prompt_builder import load_template, build_candidates_with_anchors_block, fill_template
from ..utils.llm_client import LLMCaller
from ..utils.json_parse import parse_llm_json
from ..utils.logger import get_logger

logger = get_logger(__name__)

# أزواج الخلط المعروفة — للتوثيق؛ المنطق في _confusion_pair_needs_llm.
CONFUSION_PAIRS: tuple[frozenset[str], ...] = (
    frozenset({"Advice Columns", "Motivational Writing"}),
    frozenset({"Religious Commentary", "Analytical Reports"}),
)


def _confusion_pair_needs_llm(text: str, top1: str, top2: str, margin: float, threshold: float) -> bool:
    """margin عالي لكن embedding يضلّل في زوج خلط — gate مستهدف بدون LLM زائد."""
    if margin < threshold:
        return False

    pair = frozenset({top1, top2})

    # Advice يُصنَّف خطأ كـ Motivational: نصيحة قصيرة/أمرية
    if pair == frozenset({"Advice Columns", "Motivational Writing"}) and top1 == "Motivational Writing":
        t = text.strip()
        if len(t) <= 95 and (t.startswith("ابدأ") or t.startswith("حاول")):
            return True
        if ("?" in t or "؟" in t) and any(w in t for w in ("كيف", "أشعر", "أواجه", "ماذا")):
            return True
        return False

    # Religious يُصنَّف خطأ كـ Analytical (نادر مع margin عالي)
    if pair == frozenset({"Religious Commentary", "Analytical Reports"}) and top1 == "Analytical Reports":
        return True

    return False


class AnchorKNNClassifier(BaseClassifier):

    def __init__(
        self,
        embedder,
        anchors: dict[str, list[str]],
        definitions: list[dict],
        knn_k: int = 3,
        margin_threshold: float = 0.04,
        top_n_for_llm: int = 3,
        broad_constrained: bool = False,
        top_n_within_broad: int = 6,
        broad_margin_min: float = 0.0,
        llm_model: str = "gpt-4o",
        template_name: str = "adjudication",
        provider: str = "openai_compatible",
        base_url: str | None = None,
        api_key_env: str | None = "OPENAI_API_KEY",
        max_tokens: int = 256,
        disambiguation_enabled: bool = True,
        fallback_classifier=None,
    ):
        self.embedder         = embedder
        self.anchors           = anchors
        self.definitions       = definitions
        self.knn_k             = knn_k
        self.margin_threshold  = margin_threshold
        self.top_n_for_llm     = top_n_for_llm
        self.broad_constrained = broad_constrained
        self.top_n_within_broad = top_n_within_broad
        self.broad_margin_min  = broad_margin_min
        self.template_name     = template_name
        self.max_tokens        = max_tokens
        self.disambiguation_enabled = disambiguation_enabled
        self.fallback_classifier = fallback_classifier

        self.genre_lookup = {d["specific_genre"]: d["broad_genre"] for d in definitions}

        self.llm = LLMCaller(provider=provider, model=llm_model, base_url=base_url, api_key_env=api_key_env)

        self.anchor_only_count = 0
        self.llm_calls_count   = 0
        self.confusion_pair_gate_count = 0
        self.full_fallback_count = 0
        self.fallback_count    = 0

        self._anchor_embeddings = None
        self._anchor_index = []  # row i -> (broad_genre, specific_genre)
        self._anchor_texts = []  # row i -> anchor text

    def fit(self) -> None:
        """يبني فهرس embeddings كل anchors مرة وحدة قبل التصنيف."""
        all_texts = []
        self._anchor_index = []
        for specific_genre, anchor_list in self.anchors.items():
            broad = self.genre_lookup.get(specific_genre, "")
            for a in anchor_list:
                all_texts.append(a)
                self._anchor_index.append((broad, specific_genre))

        self._anchor_texts = all_texts
        # anchors = "passage" لبادئة E5 الصحيحة؛ النص المُصنَّف يُرمَّز كـ"query"
        # (الافتراضي) بـpredict/raw_similarities. مُتجاهَل لموديلات غير E5.
        self._anchor_embeddings = self.embedder.encode(
            all_texts, show_progress=False, role="passage"
        )
        logger.info(
            f"AnchorKNNClassifier fitted on {len(all_texts)} anchors "
            f"across {len(self.anchors)} genres"
        )

    def _genre_scores(self, sims: np.ndarray) -> dict[str, float]:
        by_genre = defaultdict(list)
        for sim, (_, specific) in zip(sims, self._anchor_index):
            by_genre[specific].append(float(sim))

        scores = {}
        for specific, sim_list in by_genre.items():
            top_k = sorted(sim_list, reverse=True)[: self.knn_k]
            scores[specific] = sum(top_k) / len(top_k)
        return scores

    def _predict_broad(self, genre_scores: dict[str, float]) -> tuple[str, float]:
        """أقوى broad = صاحب أعلى درجة specific داخله (max، مو مجموع — عشان
        broad فيه أنواع كثيرة ما ياخذ أفضلية زائفة). يرجّع (الـbroad، الهامش عن
        ثاني broad) — الهامش يقيس مدى حسم قرار الـbroad."""
        broad_best: dict[str, float] = defaultdict(lambda: -1.0)
        for specific, score in genre_scores.items():
            b = self.genre_lookup.get(specific, "")
            if score > broad_best[b]:
                broad_best[b] = score
        ranked = sorted(broad_best.items(), key=lambda kv: kv[1], reverse=True)
        top_broad = ranked[0][0]
        margin = ranked[0][1] - (ranked[1][1] if len(ranked) > 1 else -1.0)
        return top_broad, margin

    def _select_candidates(
        self, ranking: list[tuple[str, float]], genre_scores: dict[str, float]
    ) -> list[str]:
        """المرشحات اللي يختار منها الـLLM. الافتراضي (broad_constrained=False):
        أعلى top_n_for_llm عالمياً — سلوك v8_free الأصلي بالضبط. وضع
        broad_constrained: يقيّد المرشحات لأصناف أقوى broad فقط (يشيل مرشحات
        العناقيد الغلط)، إلا لو قرار الـbroad نفسه غير حاسم (هامش < broad_margin_min)
        فنرجع للسلوك العالمي لتلك العينة حتى ما نقفل صنفاً صحيحاً بقرار broad ضعيف."""
        if not self.broad_constrained:
            return [g for g, _ in ranking[: self.top_n_for_llm]]

        predicted_broad, broad_margin = self._predict_broad(genre_scores)
        if broad_margin < self.broad_margin_min:
            return [g for g, _ in ranking[: self.top_n_for_llm]]

        within = [g for g, _ in ranking if self.genre_lookup.get(g) == predicted_broad]
        if len(within) < 2:
            return [g for g, _ in ranking[: self.top_n_for_llm]]
        return within[: self.top_n_within_broad]

    def raw_similarities(self, text: str) -> np.ndarray:
        """تشابه نص واحد مع كل anchor، خام بدون أي تجميع بـknn_k — يُستخدم
        بالمعايرة offline (calibrate.py) لتجربة قيم knn_k مختلفة بدون أي
        إعادة embedding (نفس المتجهات المحسوبة مرة وحدة تُستخدم لكل تركيبة)."""
        if self._anchor_embeddings is None:
            raise RuntimeError("Call fit() before raw_similarities().")
        query_emb = self.embedder.encode([text], show_progress=False)
        return (query_emb @ self._anchor_embeddings.T).flatten()

    def genre_scores_for_k(self, sims: np.ndarray, k: int) -> dict[str, float]:
        """مثل _genre_scores لكن بـk مختلف عن self.knn_k — يُستخدم بالمعايرة."""
        by_genre = defaultdict(list)
        for sim, (_, specific) in zip(sims, self._anchor_index):
            by_genre[specific].append(float(sim))
        scores = {}
        for specific, sim_list in by_genre.items():
            top_k = sorted(sim_list, reverse=True)[:k]
            scores[specific] = sum(top_k) / len(top_k) if top_k else -1.0
        return scores

    def predict_pure_local(self, text: str) -> dict:
        """قرار محلي بحت (أقرب نوع بالـanchors)، بدون أي استدعاء API وبدون
        أي تأثير على عدّادات الإحصائيات الحقيقية (llm_calls_count...). يُستخدم
        لقياس تمريرتي self-training (قبل/بعد) ولإسقاط نمط PURE-free."""
        if self._anchor_embeddings is None:
            raise RuntimeError("Call fit() before predict_pure_local().")
        sims = self.raw_similarities(text)
        genre_scores = self._genre_scores(sims)
        top1_specific = max(genre_scores, key=genre_scores.get)
        return {
            "broad_genre":    self.genre_lookup[top1_specific],
            "specific_genre": top1_specific,
        }

    def augment_with_confident(
        self, records: list[dict], margin_confident: float = 0.10, max_per_genre: int = 8
    ) -> dict[str, int]:
        """self-training محلي بالكامل (بدون أي استدعاء API): يمرّ على records
        بتمريرة تسجيل محلية، ويضيف النصوص اللي فرق ثقتها >= margin_confident
        كـanchors إضافية لنوعها المتوقع (باحترام حد أقصى لكل نوع، وبدون تكرار
        نفس النص أو نص أصلاً موجود بالـanchors). يعيد بناء الفهرس تلقائياً
        بعد الإضافة. يرجع عدد الإضافات لكل نوع."""
        if self._anchor_embeddings is None:
            raise RuntimeError("Call fit() before augment_with_confident().")

        candidates = []  # (margin, genre, text)
        for row in records:
            sims = self.raw_similarities(row["text"])
            genre_scores = self._genre_scores(sims)
            ranking = sorted(genre_scores.items(), key=lambda kv: kv[1], reverse=True)
            top1, top1_score = ranking[0]
            top2_score = ranking[1][1] if len(ranking) > 1 else -1.0
            margin = top1_score - top2_score
            if margin >= margin_confident:
                candidates.append((margin, top1, row["text"]))

        candidates.sort(key=lambda x: x[0], reverse=True)

        added_per_genre: dict[str, int] = defaultdict(int)
        added_texts: set[str] = set()
        for margin, genre, text in candidates:
            if text in added_texts or text in self.anchors.get(genre, []):
                continue
            if added_per_genre[genre] >= max_per_genre:
                continue
            self.anchors.setdefault(genre, []).append(text)
            added_texts.add(text)
            added_per_genre[genre] += 1

        if added_per_genre:
            logger.info(f"Pseudo-anchors added (self-training): {dict(added_per_genre)}")
            self.fit()

        return dict(added_per_genre)

    def requires_llm_disambiguation(
        self, text: str, ranking: list[tuple[str, float]], margin: float
    ) -> bool:
        """قرار محلي آمن؟ False = anchor-only؛ True = LLM (margin منخفض أو confusion gate)."""
        if margin < self.margin_threshold:
            return True
        if len(ranking) >= 2 and _confusion_pair_needs_llm(
            text, ranking[0][0], ranking[1][0], margin, self.margin_threshold
        ):
            return True
        return False

    def _top_anchors_for_genre(self, specific_genre: str, sims: np.ndarray, n: int = 3) -> list[str]:
        pairs = [
            (float(sims[i]), self._anchor_texts[i])
            for i, (_, spec) in enumerate(self._anchor_index)
            if spec == specific_genre
        ]
        pairs.sort(key=lambda x: x[0], reverse=True)
        return [text for _, text in pairs[:n]]

    def predict(self, text: str, definitions: list[dict], examples: list[dict]) -> dict:
        if self._anchor_embeddings is None:
            raise RuntimeError("Call fit() before predict().")

        query_emb = self.embedder.encode([text], show_progress=False)
        sims = (query_emb @ self._anchor_embeddings.T).flatten()

        genre_scores = self._genre_scores(sims)
        ranking = sorted(genre_scores.items(), key=lambda kv: kv[1], reverse=True)
        top1_specific, top1_score = ranking[0]
        top2_score = ranking[1][1] if len(ranking) > 1 else -1.0

        rounded_scores = {k: round(v, 4) for k, v in genre_scores.items()}
        margin = top1_score - top2_score

        if not self.requires_llm_disambiguation(text, ranking, margin):
            self.anchor_only_count += 1
            return {
                "broad_genre":    self.genre_lookup[top1_specific],
                "specific_genre": top1_specific,
                "method":         "anchor_knn",
                "genre_scores":   rounded_scores,
            }

        if margin >= self.margin_threshold and len(ranking) >= 2:
            self.confusion_pair_gate_count += 1

        if not self.disambiguation_enabled:
            # نمط PURE-free — ما نستدعي LLM إطلاقاً حتى للحالات الغامضة
            return {
                "broad_genre":    self.genre_lookup[top1_specific],
                "specific_genre": top1_specific,
                "method":         "anchor_knn_forced",
                "genre_scores":   rounded_scores,
            }

        self.llm_calls_count += 1
        candidate_specifics = self._select_candidates(ranking, genre_scores)
        result = self._disambiguate(text, candidate_specifics, definitions, sims)

        if result is None and self.fallback_classifier is not None:
            try:
                fb = self.fallback_classifier.predict(text, definitions, examples)
                self.full_fallback_count += 1
                result = {
                    "broad_genre":    fb["broad_genre"],
                    "specific_genre": fb["specific_genre"],
                    "method":         "llm_full_fallback",
                }
            except Exception as e:
                logger.warning(f"Full classifier fallback failed: {e}")

        if result is None:
            self.fallback_count += 1
            result = {
                "broad_genre":    self.genre_lookup[top1_specific],
                "specific_genre": top1_specific,
                "method":         "anchor_knn_fallback",
            }
        elif result.get("method") != "llm_full_fallback":
            result["method"] = "llm_disambiguation"

        result["genre_scores"] = rounded_scores
        return result

    def _disambiguate(
        self, text: str, candidate_specifics: list[str], definitions: list[dict], sims: np.ndarray
    ) -> dict | None:
        """يستدعي gpt-4o ليحسم بين أفضل مرشحين، مع أقرب 3 anchors لكل واحد
        كدليل. يرجع None عند أي فشل — أبداً ما يرمي استثناء."""
        defs_by_specific = {d["specific_genre"]: d for d in definitions}
        candidates_for_prompt = []
        for specific in candidate_specifics:
            d = defs_by_specific[specific]
            candidates_for_prompt.append({
                "broad_genre":              d["broad_genre"],
                "broad_genre_definition":   d["broad_genre_definition"],
                "specific_genre":           d["specific_genre"],
                "specific_genre_definition": d["specific_genre_definition"],
                "selected_anchors":         self._top_anchors_for_genre(specific, sims, n=3),
            })

        template = load_template(self.template_name)
        candidates_block = build_candidates_with_anchors_block(candidates_for_prompt)
        try:
            prompt = fill_template(template, candidates_block=candidates_block, text=text)
        except Exception as e:
            logger.warning(f"Disambiguation prompt build failed: {e}")
            return None

        try:
            raw = self.llm.complete(prompt, max_tokens=self.max_tokens, temperature=0.0)
        except Exception as e:
            logger.warning(f"Disambiguation call failed: {e}")
            return None

        parsed = parse_llm_json(raw or "")
        if not parsed:
            logger.warning(f"No JSON found in disambiguation response: {(raw or '')[:200]}")
            return None

        broad    = parsed.get("broad_genre", "").strip()
        specific = parsed.get("specific_genre", "").strip()

        valid_pairs = {(c["broad_genre"], c["specific_genre"]) for c in candidates_for_prompt}
        valid_specific = {c["specific_genre"] for c in candidates_for_prompt}

        if not broad and specific in valid_specific:
            broad = defs_by_specific[specific]["broad_genre"]

        if (broad, specific) not in valid_pairs:
            if specific in valid_specific:
                broad = defs_by_specific[specific]["broad_genre"]
            else:
                logger.warning(
                    f"Disambiguation answer not among candidates: "
                    f"broad='{broad}', specific='{specific}' | raw={(raw or '')[:120]}"
                )
                return None

        return {"broad_genre": broad, "specific_genre": specific}

    def predict_batch(
        self,
        records: list[dict],
        definitions: list[dict],
        retriever=None,
        top_k: int = 3,
    ) -> list[dict]:
        results = []
        for i, row in enumerate(records):
            prediction = self.predict(row["text"], definitions, examples=[])

            results.append({
                "id":   row["id"],
                "text": row["text"],

                "gold_broad_genre":      row.get("broad_genre", ""),
                "predicted_broad_genre": prediction["broad_genre"],

                "gold_specific_genre":      row.get("specific_genre", ""),
                "predicted_specific_genre": prediction["specific_genre"],

                "method":       prediction["method"],
                "genre_scores": prediction.get("genre_scores", {}),
            })

            print(
                f"[{i+1}/{len(records)}] "
                f"Gold: {row.get('specific_genre','')} | "
                f"Pred: {prediction['specific_genre']} | "
                f"Method: {prediction['method']}",
                flush=True,
            )

        print(
            f"\nAnchor k-NN summary: {self.anchor_only_count} resolved by anchors alone "
            f"(no API call), {self.llm_calls_count} required LLM disambiguation "
            f"({self.confusion_pair_gate_count} via confusion-pair gate, "
            f"{self.full_fallback_count} used full-classifier fallback, "
            f"{self.fallback_count} fell back to anchor top-1)."
        )

        has_gold = any(r["gold_specific_genre"] for r in results)
        if has_gold:
            method_stats = defaultdict(lambda: {"correct": 0, "total": 0})
            for r in results:
                s = method_stats[r["method"]]
                s["total"] += 1
                if r["gold_specific_genre"] == r["predicted_specific_genre"]:
                    s["correct"] += 1
            print("Accuracy per method:")
            for method, s in method_stats.items():
                acc = s["correct"] / s["total"] if s["total"] else 0.0
                print(f"  {method}: {acc:.3f} ({s['correct']}/{s['total']})")

        return results
