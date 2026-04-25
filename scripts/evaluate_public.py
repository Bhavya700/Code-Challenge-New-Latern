#!/usr/bin/env python3
"""Evaluate a trained artifact on the public split and contract counts."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.predictor import RelevantPriorsPredictor


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--public-json", type=Path, default=Path("relevant_priors_public.json"))
    parser.add_argument("--artifact-path", type=Path, default=Path("models/relevance_model.joblib"))
    args = parser.parse_args()

    data = json.loads(args.public_json.read_text())
    truth = {
        (str(row["case_id"]), str(row["study_id"])): bool(row["is_relevant_to_current"])
        for row in data["truth"]
    }
    pairs = []
    y_true = []
    for case in data["cases"]:
        current = case["current_study"]
        case_id = str(case.get("case_id") or current.get("study_id", ""))
        for prior in case.get("prior_studies", []):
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
            y_true.append(truth[(case_id, str(prior.get("study_id", "")))])

    predictor = RelevantPriorsPredictor.load(args.artifact_path)
    predictions, stats = predictor.predict_pairs(pairs, include_debug=True)
    from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score

    y_pred = np.asarray([prediction["predicted_is_relevant"] for prediction in predictions], dtype=bool)
    y_true_array = np.asarray(y_true, dtype=bool)
    report = {
        "case_count": len(data["cases"]),
        "prior_count": len(pairs),
        "prediction_count": len(predictions),
        "metrics": {
            "accuracy": float(accuracy_score(y_true_array, y_pred)),
            "precision": float(precision_score(y_true_array, y_pred, zero_division=0)),
            "recall": float(recall_score(y_true_array, y_pred, zero_division=0)),
            "f1": float(f1_score(y_true_array, y_pred, zero_division=0)),
        },
        "feature_stats": stats.feature_stats.__dict__,
    }
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
