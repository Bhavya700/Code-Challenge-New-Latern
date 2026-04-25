#!/usr/bin/env python3
"""Train the LightGBM relevant-priors classifier."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.features import FeatureBuilder
from app.text import NORMALIZER_VERSION, modality, normalize_description

LOOSER_MODALITIES = {"mam", "nm"}
STRICTER_MODALITIES = {"xr"}


def load_labeled_pairs(public_json: Path) -> tuple[list[dict[str, Any]], np.ndarray, np.ndarray, list[str]]:
    data = json.loads(public_json.read_text())
    truth = {
        (str(row["case_id"]), str(row["study_id"])): bool(row["is_relevant_to_current"])
        for row in data["truth"]
    }
    pairs: list[dict[str, Any]] = []
    labels: list[bool] = []
    groups: list[str] = []
    modalities: list[str] = []
    for case in data["cases"]:
        current = case["current_study"]
        case_id = str(case.get("case_id") or current.get("study_id", ""))
        current_modality = modality(normalize_description(current.get("study_description", "")))
        for prior in case.get("prior_studies", []):
            key = (case_id, str(prior.get("study_id", "")))
            if key not in truth:
                continue
            pairs.append(
                {
                    "case_id": case_id,
                    "study_id": str(prior.get("study_id", "")),
                    "current_description": current.get("study_description", ""),
                    "prior_description": prior.get("study_description", ""),
                    "current_date": current.get("study_date"),
                    "prior_date": prior.get("study_date"),
                }
            )
            labels.append(truth[key])
            groups.append(case_id)
            modalities.append(current_modality)
    return pairs, np.asarray(labels, dtype=bool), np.asarray(groups), modalities


def metric_dict(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score

    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
    }


def best_threshold(y_true: np.ndarray, probabilities: np.ndarray) -> tuple[float, dict[str, float]]:
    best = (0.5, {"accuracy": -1.0, "precision": 0.0, "recall": 0.0, "f1": 0.0})
    for threshold in np.linspace(0.05, 0.95, 181):
        pred = probabilities >= threshold
        metrics = metric_dict(y_true, pred)
        if (metrics["accuracy"], metrics["f1"]) > (best[1]["accuracy"], best[1]["f1"]):
            best = (float(threshold), metrics)
    return best


def tune_modality_thresholds(
    y_true: np.ndarray,
    probabilities: np.ndarray,
    modalities: list[str],
    min_examples: int,
) -> tuple[float, dict[str, float], dict[str, Any]]:
    global_threshold, global_metrics = best_threshold(y_true, probabilities)
    thresholds: dict[str, float] = {}
    per_modality: dict[str, Any] = {}
    modality_array = np.asarray(modalities)
    for current_modality in sorted(set(modalities)):
        mask = modality_array == current_modality
        if int(mask.sum()) < min_examples:
            continue
        threshold, metrics = best_threshold(y_true[mask], probabilities[mask])
        if current_modality in LOOSER_MODALITIES:
            threshold = min(threshold, global_threshold)
        if current_modality in STRICTER_MODALITIES:
            threshold = max(threshold, global_threshold)
        thresholds[current_modality] = float(threshold)
        per_modality[current_modality] = {
            "threshold": float(threshold),
            "example_count": int(mask.sum()),
            "positive_count": int(y_true[mask].sum()),
            "metrics_at_tuned_threshold": metric_dict(y_true[mask], probabilities[mask] >= threshold),
        }
    return global_threshold, thresholds, {"global": global_metrics, "by_modality": per_modality}


def apply_thresholds(
    probabilities: np.ndarray,
    modalities: list[str],
    global_threshold: float,
    modality_thresholds: dict[str, float],
) -> np.ndarray:
    return np.asarray(
        [
            probability >= modality_thresholds.get(current_modality, global_threshold)
            for probability, current_modality in zip(probabilities, modalities, strict=False)
        ],
        dtype=bool,
    )


def make_model(random_state: int) -> Any:
    from lightgbm import LGBMClassifier

    return LGBMClassifier(
        objective="binary",
        n_estimators=500,
        learning_rate=0.03,
        num_leaves=31,
        max_depth=-1,
        min_child_samples=20,
        subsample=0.85,
        subsample_freq=1,
        colsample_bytree=0.85,
        reg_lambda=1.0,
        class_weight="balanced",
        random_state=random_state,
        n_jobs=-1,
        verbosity=-1,
    )


def cross_validated_probabilities(
    feature_rows: list[dict[str, Any]],
    labels: np.ndarray,
    groups: np.ndarray,
    n_splits: int,
    random_state: int,
) -> tuple[np.ndarray, list[dict[str, Any]]]:
    from sklearn.feature_extraction import DictVectorizer
    from sklearn.model_selection import GroupKFold

    oof = np.zeros(len(labels), dtype="float64")
    folds: list[dict[str, Any]] = []
    splitter = GroupKFold(n_splits=n_splits)
    for fold_index, (train_idx, valid_idx) in enumerate(splitter.split(feature_rows, labels, groups)):
        vectorizer = DictVectorizer(sparse=True)
        x_train = vectorizer.fit_transform([feature_rows[index] for index in train_idx])
        x_valid = vectorizer.transform([feature_rows[index] for index in valid_idx])
        model = make_model(random_state + fold_index)
        model.fit(x_train, labels[train_idx])
        fold_prob = model.predict_proba(x_valid)[:, 1]
        oof[valid_idx] = fold_prob
        folds.append(
            {
                "fold": fold_index,
                "train_count": int(len(train_idx)),
                "valid_count": int(len(valid_idx)),
                "valid_positive_count": int(labels[valid_idx].sum()),
            }
        )
    return oof, folds


def without_embedding_features(feature_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    blocked = {
        "semantic_cosine",
        "semantic_cosine_x_same_modality",
        "semantic_cosine_x_body_overlap",
        "semantic_cosine_x_years",
    }
    return [
        {
            key: value
            for key, value in row.items()
            if key not in blocked and not key.startswith("semantic_for_modality=")
        }
        for row in feature_rows
    ]


def train_final_model(
    feature_rows: list[dict[str, Any]],
    labels: np.ndarray,
    random_state: int,
) -> tuple[Any, Any]:
    from sklearn.feature_extraction import DictVectorizer

    vectorizer = DictVectorizer(sparse=True)
    matrix = vectorizer.fit_transform(feature_rows)
    model = make_model(random_state)
    model.fit(matrix, labels)
    return model, vectorizer


def build_feature_cache(args: argparse.Namespace) -> None:
    pairs, labels, groups, modalities = load_labeled_pairs(args.public_json)
    builder = FeatureBuilder(
        embedding_model_name=args.embedding_model,
        embedding_cache_folder=args.embedding_cache_folder,
        enable_embeddings=True,
        embedding_local_files_only=True,
    )
    feature_rows, feature_stats = builder.build_feature_rows(pairs)
    args.feature_cache_path.parent.mkdir(parents=True, exist_ok=True)
    import joblib

    joblib.dump(
        {
            "feature_rows": feature_rows,
            "labels": labels,
            "groups": groups,
            "modalities": modalities,
            "feature_build_stats": feature_stats.__dict__,
            "embedding_cache": builder.embedding_cache,
            "public_json": str(args.public_json),
        },
        args.feature_cache_path,
    )


def fit_from_feature_cache(args: argparse.Namespace) -> None:
    import joblib

    cache = joblib.load(args.feature_cache_path)
    feature_rows = cache["feature_rows"]
    labels = cache["labels"]
    groups = cache["groups"]
    modalities = cache["modalities"]
    feature_stats = cache["feature_build_stats"]
    embedding_cache = cache["embedding_cache"]

    all_false_metrics = metric_dict(labels, np.zeros_like(labels, dtype=bool))
    body_overlap_pred = np.asarray([row["body_overlap"] >= 1.0 for row in feature_rows], dtype=bool)
    body_overlap_metrics = metric_dict(labels, body_overlap_pred)

    no_embedding_features = without_embedding_features(feature_rows)
    no_embedding_oof, no_embedding_folds = cross_validated_probabilities(
        no_embedding_features,
        labels,
        groups,
        args.n_splits,
        args.random_state,
    )
    no_embedding_threshold, no_embedding_threshold_metrics = best_threshold(labels, no_embedding_oof)

    embedding_oof, folds = cross_validated_probabilities(
        feature_rows,
        labels,
        groups,
        args.n_splits,
        args.random_state,
    )
    global_threshold, modality_thresholds, threshold_report = tune_modality_thresholds(
        labels,
        embedding_oof,
        modalities,
        args.min_threshold_examples,
    )
    global_pred = embedding_oof >= global_threshold
    modality_pred = apply_thresholds(embedding_oof, modalities, global_threshold, modality_thresholds)

    model, vectorizer = train_final_model(feature_rows, labels, args.random_state)
    args.artifact_path.parent.mkdir(parents=True, exist_ok=True)
    import joblib

    bundle = {
        "model": model,
        "vectorizer": vectorizer,
        "thresholds": modality_thresholds,
        "global_threshold": global_threshold,
        "embedding_model_name": args.embedding_model,
        "embedding_cache_folder": args.embedding_cache_folder,
        "embedding_local_files_only": True,
        "embedding_cache": embedding_cache,
        "embedding_cache_path": str(args.artifact_path.parent / "embedding_cache.joblib"),
        "embedding_device": "cpu",
        "normalizer_version": NORMALIZER_VERSION,
        "feature_columns": vectorizer.get_feature_names_out().tolist(),
        "metadata": {
            "training_pair_count": int(len(labels)),
            "positive_count": int(labels.sum()),
            "negative_count": int((~labels).sum()),
            "public_json": str(cache["public_json"]),
            "n_splits": args.n_splits,
        },
    }
    joblib.dump(bundle, args.artifact_path)
    joblib.dump(embedding_cache, args.artifact_path.parent / "embedding_cache.joblib")

    report = {
        "dataset": {
            "pair_count": int(len(labels)),
            "positive_count": int(labels.sum()),
            "negative_count": int((~labels).sum()),
        },
        "feature_build_stats": feature_stats,
        "baselines": {
            "all_false": all_false_metrics,
            "body_overlap": body_overlap_metrics,
        },
        "lightgbm_without_embeddings": {
            "global_threshold": no_embedding_threshold,
            "metrics": no_embedding_threshold_metrics,
            "folds": no_embedding_folds,
        },
        "lightgbm_with_embeddings_global_threshold": {
            "global_threshold": global_threshold,
            "metrics": metric_dict(labels, global_pred),
        },
        "lightgbm_with_embeddings_modality_thresholds": {
            "global_threshold": global_threshold,
            "thresholds": modality_thresholds,
            "metrics": metric_dict(labels, modality_pred),
            "threshold_report": threshold_report,
            "folds": folds,
        },
        "artifact_path": str(args.artifact_path),
    }
    args.report_path.parent.mkdir(parents=True, exist_ok=True)
    args.report_path.write_text(json.dumps(report, indent=2, sort_keys=True))
    print(json.dumps(report["lightgbm_with_embeddings_modality_thresholds"], indent=2, sort_keys=True))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--public-json", type=Path, default=Path("relevant_priors_public.json"))
    parser.add_argument("--artifact-path", type=Path, default=Path("models/relevance_model.joblib"))
    parser.add_argument("--report-path", type=Path, default=Path("reports/training_metrics.json"))
    parser.add_argument("--feature-cache-path", type=Path, default=Path("reports/training_feature_cache.joblib"))
    parser.add_argument("--embedding-model", default="sentence-transformers/all-MiniLM-L6-v2")
    parser.add_argument("--embedding-cache-folder", default="models/sentence-transformers")
    parser.add_argument("--n-splits", type=int, default=5)
    parser.add_argument("--min-threshold-examples", type=int, default=100)
    parser.add_argument("--random-state", type=int, default=20260424)
    parser.add_argument("--fit-from-cache", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()

    if args.fit_from_cache:
        fit_from_feature_cache(args)
        return

    build_feature_cache(args)
    command = [
        sys.executable,
        str(Path(__file__).resolve()),
        "--fit-from-cache",
        "--feature-cache-path",
        str(args.feature_cache_path),
        "--artifact-path",
        str(args.artifact_path),
        "--report-path",
        str(args.report_path),
        "--embedding-model",
        args.embedding_model,
        "--embedding-cache-folder",
        args.embedding_cache_folder,
        "--n-splits",
        str(args.n_splits),
        "--min-threshold-examples",
        str(args.min_threshold_examples),
        "--random-state",
        str(args.random_state),
    ]
    env = os.environ.copy()
    env.setdefault("TOKENIZERS_PARALLELISM", "false")
    env.setdefault("OMP_NUM_THREADS", "2")
    subprocess.run(command, check=True, env=env)


if __name__ == "__main__":
    main()
