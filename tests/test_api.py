from app.config import settings


def test_health(client):
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_predict_positive_text(client, auth_headers):
    payload = {"text": "I really love this product"}
    response = client.post(
        f"{settings.API_PREFIX}/predict",
        json=payload,
        headers=auth_headers,
    )

    assert response.status_code == 200

    data = response.json()
    assert data["sentiment"] in {"positive", "negative"}
    assert 0.0 <= data["confidence"] <= 1.0


def test_predict_negative_text(client, auth_headers):
    payload = {"text": "This is terrible and disappointing"}
    response = client.post(
        f"{settings.API_PREFIX}/predict",
        json=payload,
        headers=auth_headers,
    )

    assert response.status_code == 200

    data = response.json()
    assert data["sentiment"] in {"positive", "negative"}
    assert 0.0 <= data["confidence"] <= 1.0


def test_predict_invalid_input(client, auth_headers):
    payload = {"text": ""}
    response = client.post(
        f"{settings.API_PREFIX}/predict",
        json=payload,
        headers=auth_headers,
    )

    assert response.status_code == 422


def test_missing_api_key(client):
    payload = {"text": "Hello"}

    response = client.post(
        f"{settings.API_PREFIX}/predict",
        json=payload,
    )

    assert response.status_code == 401


# --------------------------------------------------
# Batch tests
# --------------------------------------------------

def test_predict_batch_success(client, auth_headers):
    payload = {
        "texts": [
            "I love this product",
            "This is awful",
            "It works as expected"
        ]
    }

    response = client.post(
        f"{settings.API_PREFIX}/predict-batch",
        json=payload,
        headers=auth_headers,
    )

    assert response.status_code == 200

    data = response.json()
    assert "results" in data
    assert isinstance(data["results"], list)
    assert len(data["results"]) == len(payload["texts"])

    for item in data["results"]:
        assert item["sentiment"] in {"positive", "negative"}
        assert 0.0 <= item["confidence"] <= 1.0


def test_predict_batch_empty_list(client, auth_headers):
    payload = {"texts": []}

    response = client.post(
        f"{settings.API_PREFIX}/predict-batch",
        json=payload,
        headers=auth_headers,
    )

    assert response.status_code == 422


def test_predict_batch_missing_api_key(client):
    payload = {
        "texts": ["Hello world", "Another text"]
    }

    response = client.post(
        f"{settings.API_PREFIX}/predict-batch",
        json=payload,
    )

    assert response.status_code == 401
