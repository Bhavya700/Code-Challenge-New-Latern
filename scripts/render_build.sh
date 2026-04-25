#!/usr/bin/env bash
set -euo pipefail

pip install -r requirements.txt
python scripts/download_embedding_model.py
python scripts/build_embedding_cache.py \
  --public-json relevant_priors_public.json \
  --cache-path models/embedding_cache.joblib
if [ ! -f models/relevance_model.joblib ]; then
  python scripts/train_model.py \
    --public-json relevant_priors_public.json \
    --artifact-path models/relevance_model.joblib \
    --report-path reports/training_metrics.json
fi
