"""
run_synanchor.py — end-to-end SynAnchor inference.

Given a genre-definitions file and a texts file, produces a submission of
(broad_genre, specific_genre) predictions. Reproduces the flat pipeline that
scored 0.6006 on the AraGenre 2026 test set:

    definitions  ->  anchors (GPT-4o, cached)  ->  BGE-M3 embed + k-NN
                 ->  GPT-5 chooses among the 3 nearest genres  ->  submission

High-confidence texts (embedding margin >= margin_threshold) are resolved from
anchors alone; only ambiguous texts reach the LLM.

Usage:
    export OPENAI_API_KEY=...
    python scripts/run_synanchor.py \
        --config configs/synanchor.yaml \
        --definitions path/to/genre_definitions.json \
        --texts path/to/texts.json \
        --output submission.json

`texts.json` is a list of {"id": "...", "text": "..."}.
"""
import argparse
import sys
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.retrieval.embedder import build_embedder
from src.anchors.anchor_generator import generate_anchors_v2
from src.classifier.anchor_knn_classifier import AnchorKNNClassifier
from src.utils.data_loader import load_definitions, load_texts, texts_to_records
from src.utils.submission import save_submission
from src.utils.logger import get_logger

logger = get_logger("run_synanchor")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/synanchor.yaml")
    ap.add_argument("--definitions", required=True, help="genre definitions JSON")
    ap.add_argument("--texts", required=True, help="texts JSON: list of {id, text}")
    ap.add_argument("--output", default="submission.json", help="where to write predictions")
    args = ap.parse_args()

    cfg = yaml.safe_load(open(args.config, encoding="utf-8"))
    a, r, casc, dis = cfg["anchors"], cfg["retrieval"], cfg["decision"], cfg["disambiguation"]

    definitions = load_definitions(args.definitions)
    logger.info(f"Loaded {len(definitions)} genre definitions.")

    # Stage 0-1: embedder + anchors (loads the cache if present, else generates once)
    embedder = build_embedder(provider=r.get("embedding_provider", "local"),
                              model_name=r["embedding_model"])
    n_boundary = a.get("boundary_anchors", 12)
    n_persona = max(a.get("n_anchors", 24) - n_boundary, 1)
    anchors = generate_anchors_v2(
        definitions_path=args.definitions, embedder=embedder, cache_dir=a["cache_dir"],
        n_persona=n_persona, n_boundary=n_boundary, qa_pass=a.get("qa_pass", True),
        model=a["generator_model"], provider=a.get("provider", "openai_compatible"),
        base_url=a.get("base_url"), api_key_env=a.get("api_key_env", "OPENAI_API_KEY"),
        cache_version=a.get("version", 4),
    )
    logger.info(f"Anchors: {sum(len(v) for v in anchors.values())} across {len(anchors)} genres.")

    # Stage 2: flat anchor-kNN + LLM adjudication
    clf = AnchorKNNClassifier(
        embedder=embedder, anchors=anchors, definitions=definitions,
        knn_k=r.get("knn_k", 3),
        margin_threshold=casc["margin_threshold"], top_n_for_llm=casc["top_n_for_llm"],
        llm_model=dis["model"], template_name=dis.get("template", "adjudication"),
        provider=dis.get("provider", "openai_compatible"), base_url=dis.get("base_url"),
        api_key_env=dis.get("api_key_env", "OPENAI_API_KEY"),
        max_tokens=dis.get("max_tokens", 4096),
        disambiguation_enabled=dis.get("enabled", True),
    )
    clf.fit()

    records = texts_to_records(load_texts(args.texts))
    logger.info(f"Classifying {len(records)} texts...")
    predictions = clf.predict_batch(records=records, definitions=definitions)

    save_submission(predictions, args.output)
    logger.info(
        f"Done. anchor-only={clf.anchor_only_count} | LLM={clf.llm_calls_count} | "
        f"fallback={clf.fallback_count}  ->  {args.output}"
    )


if __name__ == "__main__":
    main()
