from tests.conftest import make_pdf_bytes

POLICY_TEXT = (
    "Acme Corporation employee handbook. "
    "The company's leave policy grants employees 20 paid leaves annually. "
    "Unused leaves may be carried forward for one calendar year."
)
SAFETY_TEXT = (
    "Workplace safety manual. Emergency exits must remain unobstructed. "
    "Fire extinguishers are inspected every six months by facilities staff."
)


def test_retrieval_returns_relevant_chunk(client):
    files = {"file": ("company_policy.pdf", make_pdf_bytes(POLICY_TEXT), "application/pdf")}
    client.post("/api/v1/documents/upload", files=files)
    response = client.post("/api/v1/ask", json={"question": "How many paid leaves do employees get?"})
    assert response.status_code == 200
    payload = response.json()
    assert payload["retrieval"]["chunks_retrieved"] >= 1
    joined = " ".join(chunk["text"].lower() for chunk in payload["retrieved_chunks"])
    assert "leave" in joined
    assert payload["sources"][0]["page_number"] >= 1


def test_deleted_document_is_removed_from_retrieval(client):
    first = client.post(
        "/api/v1/documents/upload",
        files={"file": ("company_policy.pdf", make_pdf_bytes(POLICY_TEXT), "application/pdf")},
    ).json()
    client.post(
        "/api/v1/documents/upload",
        files={"file": ("safety.pdf", make_pdf_bytes(SAFETY_TEXT), "application/pdf")},
    )
    client.delete(f"/api/v1/documents/{first['document_id']}")
    response = client.post("/api/v1/ask", json={"question": "What is the leave policy?"})
    assert response.status_code == 200
    payload = response.json()
    source_ids = {item["document_id"] for item in payload["sources"]}
    chunk_ids = {item["document_id"] for item in payload["retrieved_chunks"]}
    assert first["document_id"] not in source_ids
    assert first["document_id"] not in chunk_ids


def test_document_filter_limits_retrieval(client):
    policy = client.post(
        "/api/v1/documents/upload",
        files={"file": ("company_policy.pdf", make_pdf_bytes(POLICY_TEXT), "application/pdf")},
    ).json()
    safety = client.post(
        "/api/v1/documents/upload",
        files={"file": ("safety.pdf", make_pdf_bytes(SAFETY_TEXT), "application/pdf")},
    ).json()
    response = client.post(
        "/api/v1/ask",
        json={"question": "What is inspected every six months?", "document_ids": [safety["document_id"]]},
    )
    assert response.status_code == 200
    payload = response.json()
    assert all(chunk["document_id"] == safety["document_id"] for chunk in payload["retrieved_chunks"])
    assert all(source["document_id"] != policy["document_id"] for source in payload["sources"])
