from tests.conftest import make_pdf_bytes

POLICY_TEXT = (
    "Acme Corporation employee handbook. "
    "The company's leave policy grants employees 20 paid leaves annually. "
    "Unused leaves may be carried forward for one calendar year."
)


def _upload(client) -> str:
    files = {"file": ("company_policy.pdf", make_pdf_bytes(POLICY_TEXT), "application/pdf")}
    response = client.post("/api/v1/documents/upload", files=files)
    assert response.status_code == 201, response.text
    return response.json()["document_id"]


def test_ask_question(client):
    _upload(client)
    response = client.post(
        "/api/v1/ask",
        json={"question": "What is the company's leave policy?"},
    )
    assert response.status_code == 200, response.text
    payload = response.json()
    assert payload["success"] is True
    assert "20" in payload["answer"]
    assert payload["retrieval"]["chunks_retrieved"] >= 1
    assert payload["sources"]
    assert payload["sources"][0]["filename"] == "company_policy.pdf"
    assert payload["sources"][0]["page_number"] == 1
    assert payload["performance"]["total_time_ms"] >= 0
    assert payload["llm_used"] is True


def test_ask_with_unknown_document_id(client):
    response = client.post(
        "/api/v1/ask",
        json={
            "question": "What is the leave policy?",
            "document_ids": ["00000000-0000-0000-0000-000000000000"],
        },
    )
    assert response.status_code == 404


def test_answer_not_in_documents(client):
    _upload(client)
    response = client.post(
        "/api/v1/ask",
        json={"question": "What is the quantum chromodynamics coupling constant used by finance?"},
    )
    assert response.status_code == 200
    payload = response.json()
    if payload["retrieval"]["chunks_retrieved"] == 0:
        assert "not found" in payload["answer"].lower()
        assert payload["llm_used"] is False


def test_ask_when_ollama_unavailable(client_without_llm):
    files = {"file": ("company_policy.pdf", make_pdf_bytes(POLICY_TEXT), "application/pdf")}
    assert client_without_llm.post("/api/v1/documents/upload", files=files).status_code == 201
    response = client_without_llm.post(
        "/api/v1/ask",
        json={"question": "What is the company's leave policy?"},
    )
    assert response.status_code == 503
    assert response.json()["code"] == "llm_unavailable"
