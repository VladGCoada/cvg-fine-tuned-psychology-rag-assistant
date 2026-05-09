from fastapi.testclient import TestClient

from app.core.config import AppSettings
from app.main import create_app


def test_chat_api_health_and_empty_corpus(tmp_path):
    app = create_app(AppSettings(sqlite_path=str(tmp_path / "api.sqlite3")))
    client = TestClient(app)

    health = client.get("/health")
    assert health.status_code == 200
    assert health.json()["ok"] is True

    response = client.post("/chat", json={"query": "What is CBT?"})
    assert response.status_code == 200
    assert "answer" in response.json()
