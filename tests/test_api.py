import pytest

from fastapi.testclient import TestClient

from api.main import app


@pytest.fixture(scope="module")
def client():

    with TestClient(app) as test_client:

        yield test_client


def test_home(client):

    response = client.get("/")

    assert response.status_code == 200

    assert response.json() == {
        "message": "Welcome to SpamGuard API"
    }


def test_health(client):

    response = client.get("/health")

    assert response.status_code == 200

    data = response.json()

    assert data["status"] == "healthy"

    assert data["model_version"]


def test_prediction_response(client):

    response = client.post(
        "/predict",
        json={
            "message": "Congratulations! Claim your prize."
        }
    )

    assert response.status_code == 200

    data = response.json()

    assert data["prediction"] in ["spam", "ham"]

    assert "spam_probability" in data

    assert "ham_probability" in data

    assert "model_version" in data


def test_probability_values(client):

    response = client.post(
        "/predict",
        json={
            "message": "Are you coming home tonight?"
        }
    )

    assert response.status_code == 200

    data = response.json()

    spam = data["spam_probability"]

    ham = data["ham_probability"]

    assert 0 <= spam <= 1

    assert 0 <= ham <= 1

    assert spam + ham == pytest.approx(1.0)


def test_empty_message(client):

    response = client.post(
        "/predict",
        json={"message": ""}
    )

    assert response.status_code == 422


def test_whitespace_message(client):

    response = client.post(
        "/predict",
        json={"message": "   "}
    )

    assert response.status_code == 422


def test_missing_message(client):

    response = client.post(
        "/predict",
        json={}
    )

    assert response.status_code == 422


def test_invalid_endpoint(client):

    response = client.get("/invalid")

    assert response.status_code == 404