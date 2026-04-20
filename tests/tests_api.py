from fastapi.testclient import TestClient
from api.main import app

client = TestClient(app)


def test_health():
    resp = client.get("/")
    assert resp.status_code == 200
    assert resp.json() == {"status": "ok"}


def test_predict():
    resp = client.post(
        "/predict",
        json={"text": "Congratulations! Youve won a free iPhone. Click here!"},
    )
    assert resp.status_code == 200
    data = resp.json()
    assert "is_spam" in data
    assert "proba" in data
    assert 0 < data["proba"] < 1
    assert data["is_spam"] is True
