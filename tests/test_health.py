def test_root(client):
    response = client.get("/")
    assert response.status_code == 200
    payload = response.json()
    assert payload["name"] == "DocuMind AI"
    assert payload["status"] == "running"


def test_health(client):
    response = client.get("/health")
    assert response.status_code == 200
    payload = response.json()
    assert payload["api"]["available"] is True
    assert payload["storage"]["available"] is True
    assert payload["embedding_model"]["available"] is True
    assert payload["ollama"]["available"] is True
    assert payload["status"] in {"ok", "degraded"}


def test_health_without_ollama(client_without_llm):
    response = client_without_llm.get("/health")
    assert response.status_code == 200
    payload = response.json()
    assert payload["api"]["available"] is True
    assert payload["ollama"]["available"] is False
    assert payload["status"] == "degraded"
