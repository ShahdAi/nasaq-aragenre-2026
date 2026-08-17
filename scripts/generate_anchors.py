"""
generate_anchors.py — Stage 0 of SynAnchor.

Generates the synthetic Arabic "anchors" for every genre in a definitions file
and caches them to disk. Run once per definitions file; the classifier then
loads the cache with zero further generation cost. A pre-generated cache for the
official test definitions ships in data/anchors/, so this step is only needed
for a NEW definitions file.

Usage:
    export OPENAI_API_KEY=...
    python scripts/generate_anchors.py \
        --config configs/synanchor.yaml \
        --definitions path/to/genre_definitions.json
"""
import argparse
import sys
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.retrieval.embedder import build_embedder
from src.anchors.anchor_generator import generate_anchors_v2
from src.utils.logger import get_logger

logger = get_logger("generate_anchors")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/synanchor.yaml")
    ap.add_argument("--definitions", required=True,
                    help="JSON file of genre definitions (broad + specific, English).")
    args = ap.parse_args()

    cfg = yaml.safe_load(open(args.config, encoding="utf-8"))
    a = cfg["anchors"]

    embedder = build_embedder(
        provider=cfg["retrieval"].get("embedding_provider", "local"),
        model_name=cfg["retrieval"]["embedding_model"],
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
    total = sum(len(v) for v in anchors.values())
    logger.info(f"Anchors ready: {total} across {len(anchors)} genres "
                f"(cached under {a['cache_dir']}/).")


if __name__ == "__main__":
    main()
