"""Model artifact loading and vectorized batch prediction."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any
import warnings

from app.features import FeatureBuilder, FeatureBuildStats
from app.text import modality, normalize_description

DEFAULT_ARTIFACT_PATH = Path("models/relevance_model.joblib")


@dataclass
class PredictionResult:
    case_id: str
    study_id: str
    predicted_is_relevant: bool
    probability: float
    threshold: float
    current_modality: str


@dataclass
class BatchPredictionStats:
    pair_count: int
    feature_stats: FeatureBuildStats


class RelevantPriorsPredictor:
    def __init__(
        self,
        model: Any,
        vectorizer: Any,
        thresholds: dict[str, float],
        global_threshold: float,
        feature_builder: FeatureBuilder,
        metadata: dict[str, Any],
    ) -> None:
        self.model = model
        self.vectorizer = vectorizer
        self.thresholds = thresholds
        self.global_threshold = global_threshold
        self.feature_builder = feature_builder
        self.metadata = metadata

    @classmethod
    def load(cls, artifact_path: str | Path = DEFAULT_ARTIFACT_PATH) -> "RelevantPriorsPredictor":
        import joblib

        path = Path(artifact_path)
        bundle = joblib.load(path)
        embedding_model_name = bundle["embedding_model_name"]
        embedding_cache = bundle.get("embedding_cache")
        if embedding_cache is None:
            cache_path = Path(
                bundle.get(
                    "embedding_cache_path",
                    Path(path).parent / "embedding_cache.joblib",
                )
            )
            if cache_path.exists():
                embedding_cache = joblib.load(cache_path)
        feature_builder = FeatureBuilder(
            embedding_model_name=embedding_model_name,
            embedding_cache_folder=bundle.get("embedding_cache_folder"),
            embedding_local_files_only=bool(bundle.get("embedding_local_files_only", True)),
            initial_embedding_cache=embedding_cache,
            embedding_device=str(bundle.get("embedding_device", "cpu")),
            enable_embeddings=True,
        )
        return cls(
            model=bundle["model"],
            vectorizer=bundle["vectorizer"],
            thresholds={str(key): float(value) for key, value in bundle["thresholds"].items()},
            global_threshold=float(bundle["global_threshold"]),
            feature_builder=feature_builder,
            metadata=bundle.get("metadata", {}),
        )

    def predict_pairs(
        self,
        pairs: list[dict[str, Any]],
        include_debug: bool = False,
    ) -> tuple[list[dict[str, Any]], BatchPredictionStats]:
        if not pairs:
            return [], BatchPredictionStats(pair_count=0, feature_stats=FeatureBuildStats())

        feature_rows, feature_stats = self.feature_builder.build_feature_rows(pairs)
        feature_matrix = self.vectorizer.transform(feature_rows)
        with warnings.catch_warnings():
            warnings.filterwarnings(
                "ignore",
                message="'force_all_finite' was renamed to 'ensure_all_finite'",
                category=FutureWarning,
            )
            probabilities = self.model.predict_proba(feature_matrix)[:, 1]

        predictions: list[dict[str, Any]] = []
        for pair, probability in zip(pairs, probabilities, strict=False):
            current_modality = modality(normalize_description(pair.get("current_description", "")))
            threshold = self.thresholds.get(current_modality, self.global_threshold)
            predicted = bool(float(probability) >= threshold)
            row = {
                "case_id": str(pair.get("case_id", "")),
                "study_id": str(pair.get("study_id", "")),
                "predicted_is_relevant": predicted,
            }
            if include_debug:
                row.update(
                    {
                        "probability": float(probability),
                        "threshold": threshold,
                        "current_modality": current_modality,
                    }
                )
            predictions.append(row)

        return predictions, BatchPredictionStats(pair_count=len(pairs), feature_stats=feature_stats)
