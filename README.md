# Relevant Priors API

FastAPI service for the relevant-priors coding challenge. It serves a LightGBM classifier trained on engineered radiology text features plus local MiniLM semantic similarity.

## Local Setup

```bash
python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python scripts/download_embedding_model.py
python scripts/build_embedding_cache.py
python scripts/train_model.py
```

## Run The API

```bash
uvicorn app.main:app --host 0.0.0.0 --port 8000
```

Submit the deployed `POST /predict` URL. `POST /` is also supported for quick contract checks.

## Validate

```bash
pytest
python scripts/evaluate_public.py
```

The public split should return exactly `27,614` predictions for `996` cases.

## Render

This repo includes `render.yaml`, `Procfile`, `runtime.txt`, and `scripts/render_build.sh`. Render installs dependencies, downloads `sentence-transformers/all-MiniLM-L6-v2`, precomputes the public-description embedding cache, trains the LightGBM artifact if it is not already present, and starts:

```bash
uvicorn app.main:app --host 0.0.0.0 --port $PORT
```

## Package

```bash
zip -r relevant-priors-submission.zip . \
  -x ".venv/*" "__pycache__/*" ".pytest_cache/*" "models/sentence-transformers/*" "reports/training_feature_cache.joblib"
```
