"""
eval_dev.py — evaluate SynAnchor on the dev split against gold labels.

Usage:
    export OPENAI_API_KEY=...
    python scripts/eval_dev.py \
        --config configs/synanchor.yaml \
        --definitions data/dev_genre_definitions.json \
        --texts data/dev.json \
        --gold data/dev_gold.json \
        --output outputs/dev_predictions.json \
        --report outputs/dev_error_report.json
"""
import argparse
import json
import os
import sys
from collections import Counter, defaultdict
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.retrieval.embedder import build_embedder
from src.anchors.anchor_generator import generate_anchors_v2
from src.classifier.anchor_knn_classifier import AnchorKNNClassifier
from src.utils.data_loader import load_definitions, load_texts, load_gold, merge_texts_and_gold
from src.utils.submission import save_submission
from src.utils.logger import get_logger

logger = get_logger("eval_dev")


def macro_f1(y_true: list[str], y_pred: list[str], labels: list[str]) -> float:
    f1s = []
    for label in labels:
        tp = sum(1 for t, p in zip(y_true, y_pred) if t == label and p == label)
        fp = sum(1 for t, p in zip(y_true, y_pred) if t != label and p == label)
        fn = sum(1 for t, p in zip(y_true, y_pred) if t == label and p != label)
        if tp == 0 and fp == 0 and fn == 0:
            continue
        prec = tp / (tp + fp) if (tp + fp) else 0.0
        rec = tp / (tp + fn) if (tp + fn) else 0.0
        f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0
        f1s.append(f1)
    return sum(f1s) / len(f1s) if f1s else 0.0


def per_label_stats(y_true: list[str], y_pred: list[str], labels: list[str]) -> dict:
    stats = {}
    for label in labels:
        tp = sum(1 for t, p in zip(y_true, y_pred) if t == label and p == label)
        fp = sum(1 for t, p in zip(y_true, y_pred) if t != label and p == label)
        fn = sum(1 for t, p in zip(y_true, y_pred) if t == label and p != label)
        support = sum(1 for t in y_true if t == label)
        prec = tp / (tp + fp) if (tp + fp) else 0.0
        rec = tp / (tp + fn) if (tp + fn) else 0.0
        f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0
        stats[label] = {
            "support": support,
            "precision": round(prec, 4),
            "recall": round(rec, 4),
            "f1": round(f1, 4),
            "tp": tp,
            "fp": fp,
            "fn": fn,
        }
    return stats


def build_error_report(results: list[dict], max_examples_per_pair: int = 3) -> dict:
    errors = [r for r in results if r["gold_specific_genre"] != r["predicted_specific_genre"]]
    confusion = Counter(
        (r["gold_specific_genre"], r["predicted_specific_genre"]) for r in errors
    )

    examples_by_pair: dict[str, list[dict]] = defaultdict(list)
    for r in errors:
        pair_key = f"{r['gold_specific_genre']} -> {r['predicted_specific_genre']}"
        if len(examples_by_pair[pair_key]) >= max_examples_per_pair:
            continue
        examples_by_pair[pair_key].append({
            "id": r["id"],
            "text": r["text"],
            "gold_broad": r["gold_broad_genre"],
            "gold_specific": r["gold_specific_genre"],
            "pred_broad": r["predicted_broad_genre"],
            "pred_specific": r["predicted_specific_genre"],
            "method": r["method"],
            "genre_scores": r.get("genre_scores", {}),
        })

    method_errors = Counter(r["method"] for r in errors)
    return {
        "total_errors": len(errors),
        "confusion_pairs": [
            {"gold": g, "pred": p, "count": c}
            for (g, p), c in confusion.most_common()
        ],
        "errors_by_method": dict(method_errors),
        "examples_by_confusion_pair": dict(examples_by_pair),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/synanchor.yaml")
    ap.add_argument("--definitions", required=True)
    ap.add_argument("--texts", required=True)
    ap.add_argument("--gold", required=True)
    ap.add_argument("--output", default="outputs/dev_predictions.json")
    ap.add_argument("--report", default="outputs/dev_error_report.json")
    ap.add_argument("--no-llm", action="store_true", help="disable LLM disambiguation (embedding-only)")
    args = ap.parse_args()

    if args.no_llm and not os.getenv("OPENAI_API_KEY"):
        os.environ["OPENAI_API_KEY"] = "offline-eval-placeholder"

    cfg = yaml.safe_load(open(args.config, encoding="utf-8"))
    a, r, casc, dis = cfg["anchors"], cfg["retrieval"], cfg["decision"], cfg["disambiguation"]

    definitions = load_definitions(args.definitions)
    texts = load_texts(args.texts)
    gold = load_gold(args.gold)
    records = merge_texts_and_gold(texts, gold)
    logger.info(f"Loaded {len(records)} dev records with gold labels.")

    embedder = build_embedder(
        provider=r.get("embedding_provider", "local"),
        model_name=r["embedding_model"],
    )
    n_boundary = a.get("boundary_anchors", 12)
    n_persona = max(a.get("n_anchors", 24) - n_boundary, 1)
    anchors = generate_anchors_v2(
        definitions_path=args.definitions,
        embedder=embedder,
        cache_dir=a["cache_dir"],
        n_persona=n_persona,
        n_boundary=n_boundary,
        qa_pass=a.get("qa_pass", True),
        model=a["generator_model"],
        provider=a.get("provider", "openai_compatible"),
        base_url=a.get("base_url"),
        api_key_env=a.get("api_key_env", "OPENAI_API_KEY"),
        cache_version=a.get("version", 4),
    )

    clf = AnchorKNNClassifier(
        embedder=embedder,
        anchors=anchors,
        definitions=definitions,
        knn_k=r.get("knn_k", 3),
        margin_threshold=casc["margin_threshold"],
        top_n_for_llm=casc["top_n_for_llm"],
        llm_model=dis["model"],
        template_name=dis.get("template", "adjudication"),
        provider=dis.get("provider", "openai_compatible"),
        base_url=dis.get("base_url"),
        api_key_env=dis.get("api_key_env", "OPENAI_API_KEY"),
        max_tokens=dis.get("max_tokens", 4096),
        disambiguation_enabled=dis.get("enabled", True) and not args.no_llm,
    )
    clf.fit()

    results = clf.predict_batch(records=records, definitions=definitions)

    y_true_broad = [r["gold_broad_genre"] for r in results]
    y_pred_broad = [r["predicted_broad_genre"] for r in results]
    y_true_spec = [r["gold_specific_genre"] for r in results]
    y_pred_spec = [r["predicted_specific_genre"] for r in results]

    broad_labels = sorted(set(y_true_broad))
    spec_labels = sorted(set(y_true_spec))

    broad_macro_f1 = macro_f1(y_true_broad, y_pred_broad, broad_labels)
    spec_macro_f1 = macro_f1(y_true_spec, y_pred_spec, spec_labels)
    hier_macro_f1 = (broad_macro_f1 + spec_macro_f1) / 2

    metrics = {
        "n_samples": len(results),
        "accuracy_broad": sum(t == p for t, p in zip(y_true_broad, y_pred_broad)) / len(results),
        "accuracy_specific": sum(t == p for t, p in zip(y_true_spec, y_pred_spec)) / len(results),
        "macro_f1_broad": round(broad_macro_f1, 4),
        "macro_f1_specific": round(spec_macro_f1, 4),
        "hierarchical_macro_f1": round(hier_macro_f1, 4),
        "per_broad_genre": per_label_stats(y_true_broad, y_pred_broad, broad_labels),
        "per_specific_genre": per_label_stats(y_true_spec, y_pred_spec, spec_labels),
        "pipeline_stats": {
            "anchor_only": clf.anchor_only_count,
            "llm_disambiguation": clf.llm_calls_count,
            "confusion_pair_gate": clf.confusion_pair_gate_count,
            "fallback": clf.fallback_count,
        },
    }

    error_report = build_error_report(results)
    metrics["error_report_summary"] = {
        "total_errors": error_report["total_errors"],
        "top_confusion_pairs": error_report["confusion_pairs"][:10],
        "errors_by_method": error_report["errors_by_method"],
    }

    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    save_submission(results, args.output)

    full_report = {"metrics": metrics, "errors": error_report}
    with open(args.report, "w", encoding="utf-8") as f:
        json.dump(full_report, f, ensure_ascii=False, indent=2)

    print("\n=== DEV EVALUATION ===")
    print(json.dumps(metrics, ensure_ascii=False, indent=2))
    logger.info(f"Predictions -> {args.output}")
    logger.info(f"Error report -> {args.report}")


if __name__ == "__main__":
    main()
