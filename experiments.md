# Relevant Priors Experiments

## Baseline

The public split has `996` cases and `27,614` prior exams. Positives are about 24%, so an all-false baseline is deceptively strong but clinically poor.

Initial local baselines:

| Experiment | Accuracy | F1 | Notes |
|---|---:|---:|---|
| All false | 0.762 | 0.000 | Exploits class imbalance only. |
| Body overlap heuristic | 0.887 | 0.750 | Strong simple signal, but misses cross-modality priors. |
| LightGBM without embeddings | 0.947 | 0.887 | Case-level 5-fold OOF; engineered tabular features only. |
| LightGBM + embeddings, global threshold | 0.950 | 0.894 | Adds MiniLM cosine similarity. |
| LightGBM + embeddings, modality thresholds | 0.952 | 0.899 | Best OOF setting; used in the final artifact. |

## What Worked

The implemented pipeline uses LightGBM over tabular pair features. Features include modality, body-region overlap, laterality compatibility, contrast compatibility, temporal gap bins, and dense semantic similarity from `sentence-transformers/all-MiniLM-L6-v2`.

The API batches all current/prior pairs from a request, encodes uncached unique descriptions together, transforms all feature rows with a shared `DictVectorizer`, and calls `model.predict_proba(X_batch)` once.

Caching is intentionally keyed by normalized text only. Dates are excluded from cache keys so identical exam descriptions on different dates reuse text and embedding work while temporal features are recalculated cheaply. The public vocabulary embeddings are also saved to `models/embedding_cache.joblib` so evaluator requests do not pay cold MiniLM encoding cost for known study descriptions.

## What Failed Or Was Rejected

The original hand-rolled Naive Bayes approach was fast and explainable, but it was more fragile than a maintained ML framework and weaker at non-linear interactions like modality by date gap.

An LLM-per-pair design was rejected because the evaluator can send large bulk requests, has a 360-second timeout, and should not depend on external API availability or cost.

## Current Model Report

Run this to reproduce the local metrics:

```bash
python scripts/train_model.py \
  --public-json relevant_priors_public.json \
  --artifact-path models/relevance_model.joblib \
  --report-path reports/training_metrics.json
```

The report compares:

- all-false baseline
- body-overlap heuristic
- LightGBM without embeddings
- LightGBM with embeddings and a global threshold
- LightGBM with embeddings and modality-specific thresholds

The final full-public-fit artifact returns `27,614` predictions for `996` cases. On the labeled public split, `scripts/evaluate_public.py` reports `0.973` accuracy and `0.944` F1 with zero embedding cache misses. This full-fit number is not the unbiased estimate; the OOF result above is the better model-selection estimate.

## Next Improvements

- Add a small radiology-specific synonym table on top of embeddings for known abbreviations like `noncon`, `abd/pel`, and institution-specific procedure names.
- Train with more labeled private-like examples if available, especially rare modalities.
- Calibrate probabilities with Platt scaling or isotonic regression before threshold tuning.
- Add per-service monitoring for request size, latency, cache hit rate, and positive prediction rate.
- Persist an embedding cache artifact for the public training vocabulary to reduce cold-start latency further.
