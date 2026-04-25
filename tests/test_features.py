from app.features import FeatureBuilder
from app.text import body_regions, modality, normalize_description


def test_normalization_and_modality_synonyms():
    normalized = normalize_description("CT ABD/PEL W/O CNTRST")
    assert "abdomen pelvis" in normalized
    assert "without" in normalized
    assert modality(normalized) == "ct"
    assert "abdomen_pelvis" in body_regions(normalized)


def test_cache_key_excludes_dates_when_building_pair_features():
    builder = FeatureBuilder(
        embedding_model_name="unused",
        enable_embeddings=False,
    )
    pairs = [
        {
            "current_description": "CT abdomen pelvis w con",
            "prior_description": "CT ABD/PEL WITH CNTRST",
            "current_date": "2026-01-01",
            "prior_date": "2025-01-01",
        },
        {
            "current_description": "CT abdomen pelvis w con",
            "prior_description": "CT ABD/PEL WITH CNTRST",
            "current_date": "2026-01-01",
            "prior_date": "2020-01-01",
        },
    ]
    rows, stats = builder.build_feature_rows(pairs)
    assert len(rows) == 2
    assert stats.pair_cache_misses == 1
    assert stats.pair_cache_hits == 1
    assert rows[0]["years_delta"] != rows[1]["years_delta"]

