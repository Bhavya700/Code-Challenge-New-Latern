#!/usr/bin/env python3
"""Precompute embeddings for known public study descriptions."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import joblib

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.features import FeatureBuilder, FeatureBuildStats
from app.text import normalize_description


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--public-json", type=Path, default=Path("relevant_priors_public.json"))
    parser.add_argument("--cache-path", type=Path, default=Path("models/embedding_cache.joblib"))
    parser.add_argument("--embedding-model", default="sentence-transformers/all-MiniLM-L6-v2")
    parser.add_argument("--embedding-cache-folder", default="models/sentence-transformers")
    args = parser.parse_args()

    data = json.loads(args.public_json.read_text())
    descriptions = set()
    for case in data["cases"]:
        descriptions.add(normalize_description(case["current_study"].get("study_description", "")))
        for prior in case.get("prior_studies", []):
            descriptions.add(normalize_description(prior.get("study_description", "")))

    builder = FeatureBuilder(
        embedding_model_name=args.embedding_model,
        embedding_cache_folder=args.embedding_cache_folder,
        embedding_local_files_only=True,
        embedding_device="cpu",
    )
    stats = FeatureBuildStats()
    builder.ensure_embeddings(sorted(descriptions), stats)
    args.cache_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(builder.embedding_cache, args.cache_path)
    print(
        json.dumps(
            {
                "cache_path": str(args.cache_path),
                "description_count": len(descriptions),
                "embedding_count": len(builder.embedding_cache),
            },
            indent=2,
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
