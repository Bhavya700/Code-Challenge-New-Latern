import json

from fastapi.testclient import TestClient

from app.main import app


class StubPredictor:
    metadata = {}

    def predict_pairs(self, pairs, include_debug=False):
        from app.features import FeatureBuildStats
        from app.predictor import BatchPredictionStats

        predictions = [
            {
                "case_id": pair["case_id"],
                "study_id": pair["study_id"],
                "predicted_is_relevant": False,
            }
            for pair in pairs
        ]
        return predictions, BatchPredictionStats(len(pairs), FeatureBuildStats())


def test_predict_contract_returns_one_prediction_per_prior(monkeypatch):
    import app.main as main

    monkeypatch.setattr(main, "_predictor", StubPredictor())
    payload = json.load(open("API_Schema_Request.json"))
    response = TestClient(app).post("/predict", json=payload)
    assert response.status_code == 200
    body = response.json()
    assert set(body) == {"predictions"}
    assert len(body["predictions"]) == sum(len(case["prior_studies"]) for case in payload["cases"])
    assert {"case_id", "study_id", "predicted_is_relevant"} == set(body["predictions"][0])

