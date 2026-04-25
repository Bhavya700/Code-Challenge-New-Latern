#!/usr/bin/env python3
"""Download the local embedding model during build, before evaluator traffic."""

from __future__ import annotations

import argparse


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--embedding-model", default="sentence-transformers/all-MiniLM-L6-v2")
    parser.add_argument("--cache-folder", default="models/sentence-transformers")
    args = parser.parse_args()

    from sentence_transformers import SentenceTransformer

    SentenceTransformer(args.embedding_model, cache_folder=args.cache_folder)
    print(f"downloaded {args.embedding_model} into {args.cache_folder}")


if __name__ == "__main__":
    main()

