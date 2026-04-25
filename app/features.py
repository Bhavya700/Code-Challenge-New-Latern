"""Feature construction with text-only cache keys and batched embeddings."""

from __future__ import annotations

from dataclasses import dataclass
from threading import RLock
from typing import Any, Iterable

from app.text import (
    body_regions,
    contrast_status,
    date_gap_bin,
    days_between,
    laterality,
    laterality_compatible,
    modality,
    normalize_description,
    token_jaccard,
    token_set,
)


@dataclass(frozen=True)
class StudyText:
    normalized: str
    modality: str
    bodies: tuple[str, ...]
    laterality: str
    contrast: str
    tokens: frozenset[str]


@dataclass
class FeatureBuildStats:
    pair_cache_hits: int = 0
    pair_cache_misses: int = 0
    embedding_cache_hits: int = 0
    embedding_cache_misses: int = 0
    unique_descriptions_encoded: int = 0


class SentenceEmbeddingProvider:
    """Lazy local sentence-transformers wrapper."""

    def __init__(
        self,
        model_name: str,
        cache_folder: str | None = None,
        local_files_only: bool = True,
        device: str = "cpu",
    ) -> None:
        self.model_name = model_name
        self.cache_folder = cache_folder
        self.local_files_only = local_files_only
        self.device = device
        self._model = None
        self._lock = RLock()

    def _load_model(self) -> Any:
        with self._lock:
            if self._model is None:
                from sentence_transformers import SentenceTransformer

                kwargs: dict[str, Any] = {}
                if self.cache_folder:
                    kwargs["cache_folder"] = self.cache_folder
                kwargs["local_files_only"] = self.local_files_only
                kwargs["device"] = self.device
                self._model = SentenceTransformer(self.model_name, **kwargs)
            return self._model

    def encode(self, texts: list[str], batch_size: int = 16) -> Any:
        if not texts:
            import numpy as np

            return np.zeros((0, 384), dtype="float32")
        model = self._load_model()
        return model.encode(
            texts,
            batch_size=batch_size,
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=False,
        )


class FeatureBuilder:
    """Build model-ready feature dictionaries for study pairs.

    The caches are intentionally keyed by normalized text only. Date-derived
    fields are cheap and are recomputed per pair so repeated study descriptions
    on different days still reuse embedding and text features.
    """

    def __init__(
        self,
        embedding_model_name: str,
        embedding_cache_folder: str | None = None,
        enable_embeddings: bool = True,
        embedding_local_files_only: bool = True,
        initial_embedding_cache: dict[str, Any] | None = None,
        embedding_device: str = "cpu",
    ) -> None:
        self.embedding_model_name = embedding_model_name
        self.embedding_provider = (
            SentenceEmbeddingProvider(
                embedding_model_name,
                embedding_cache_folder,
                local_files_only=embedding_local_files_only,
                device=embedding_device,
            )
            if enable_embeddings
            else None
        )
        self.text_cache: dict[str, StudyText] = {}
        self.embedding_cache: dict[str, Any] = dict(initial_embedding_cache or {})
        self.pair_cache: dict[tuple[str, str], dict[str, Any]] = {}
        self._lock = RLock()

    def describe_text(self, description: object) -> StudyText:
        normalized = normalize_description(description)
        with self._lock:
            cached = self.text_cache.get(normalized)
            if cached is not None:
                return cached
            study_text = StudyText(
                normalized=normalized,
                modality=modality(normalized),
                bodies=body_regions(normalized),
                laterality=laterality(normalized),
                contrast=contrast_status(normalized),
                tokens=frozenset(token_set(normalized)),
            )
            self.text_cache[normalized] = study_text
            return study_text

    def ensure_embeddings(self, normalized_descriptions: Iterable[str], stats: FeatureBuildStats) -> None:
        if self.embedding_provider is None:
            return
        unique = []
        seen = set()
        for description in normalized_descriptions:
            if description in seen:
                continue
            seen.add(description)
            if description in self.embedding_cache:
                stats.embedding_cache_hits += 1
            else:
                stats.embedding_cache_misses += 1
                unique.append(description)
        if not unique:
            return
        embeddings = self.embedding_provider.encode(unique)
        with self._lock:
            for description, embedding in zip(unique, embeddings, strict=False):
                self.embedding_cache[description] = embedding
        stats.unique_descriptions_encoded += len(unique)

    def _cosine_similarity(self, current_norm: str, prior_norm: str) -> float:
        if self.embedding_provider is None:
            return 0.0
        current_embedding = self.embedding_cache.get(current_norm)
        prior_embedding = self.embedding_cache.get(prior_norm)
        if current_embedding is None or prior_embedding is None:
            return 0.0
        return float(current_embedding @ prior_embedding)

    def _cached_pair_features(
        self,
        current: StudyText,
        prior: StudyText,
        stats: FeatureBuildStats,
    ) -> dict[str, Any]:
        cache_key = (current.normalized, prior.normalized)
        cached = self.pair_cache.get(cache_key)
        if cached is not None:
            stats.pair_cache_hits += 1
            return cached

        stats.pair_cache_misses += 1
        current_tokens = set(current.tokens)
        prior_tokens = set(prior.tokens)
        token_overlap_count = len(current_tokens & prior_tokens)
        body_overlap = bool(set(current.bodies) & set(prior.bodies))
        same_modality = current.modality == prior.modality
        lat_compatible = laterality_compatible(current.laterality, prior.laterality)
        semantic_cosine = self._cosine_similarity(current.normalized, prior.normalized)

        features: dict[str, Any] = {
            "semantic_cosine": semantic_cosine,
            "semantic_cosine_x_same_modality": semantic_cosine * float(same_modality),
            "semantic_cosine_x_body_overlap": semantic_cosine * float(body_overlap),
            "current_modality": current.modality,
            "prior_modality": prior.modality,
            "modality_pair": f"{current.modality}|{prior.modality}",
            "body_overlap": float(body_overlap),
            "same_modality": float(same_modality),
            "exact_description_match": float(current.normalized == prior.normalized),
            "token_overlap_count": float(token_overlap_count),
            "token_jaccard": token_jaccard(current_tokens, prior_tokens),
            "laterality_pair": f"{current.laterality}|{prior.laterality}",
            "laterality_compatible": float(lat_compatible),
            "contrast_pair": f"{current.contrast}|{prior.contrast}",
            "contrast_match": float(current.contrast == prior.contrast),
        }
        for body in current.bodies:
            features[f"current_body={body}"] = 1.0
        for body in prior.bodies:
            features[f"prior_body={body}"] = 1.0
        for current_body in current.bodies:
            for prior_body in prior.bodies:
                features[f"body_pair={current_body}|{prior_body}"] = 1.0
        features[f"body_overlap_for_modality={current.modality}"] = float(body_overlap)
        features[f"same_modality_for_body_overlap={current.modality}"] = float(
            same_modality and body_overlap
        )

        with self._lock:
            self.pair_cache[cache_key] = features
        return features

    def build_feature_rows(self, pairs: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], FeatureBuildStats]:
        stats = FeatureBuildStats()
        current_texts = [self.describe_text(pair.get("current_description", "")) for pair in pairs]
        prior_texts = [self.describe_text(pair.get("prior_description", "")) for pair in pairs]

        self.ensure_embeddings(
            [text.normalized for text in current_texts] + [text.normalized for text in prior_texts],
            stats,
        )

        rows: list[dict[str, Any]] = []
        for pair, current, prior in zip(pairs, current_texts, prior_texts, strict=False):
            cached_features = self._cached_pair_features(current, prior, stats)
            features = dict(cached_features)

            days_delta = days_between(pair.get("current_date"), pair.get("prior_date"))
            years_delta = 0.0 if days_delta != days_delta else max(days_delta, 0.0) / 365.25
            gap_bin = date_gap_bin(days_delta)

            features.update(
                {
                    "days_delta": 0.0 if days_delta != days_delta else days_delta,
                    "years_delta": years_delta,
                    "log1p_years_delta": 0.0 if years_delta <= 0 else __import__("math").log1p(years_delta),
                    "date_gap_bin": gap_bin,
                    "modality_date_gap": f"{current.modality}|{gap_bin}",
                    "body_overlap_x_years": features["body_overlap"] * years_delta,
                    "same_modality_x_years": features["same_modality"] * years_delta,
                    "semantic_cosine_x_years": features["semantic_cosine"] * years_delta,
                    f"years_delta_for_modality={current.modality}": years_delta,
                    f"semantic_for_modality={current.modality}": features["semantic_cosine"],
                }
            )
            rows.append(features)
        return rows, stats
