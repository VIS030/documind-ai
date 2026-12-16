from tests.conftest import make_docx_bytes, make_empty_pdf_bytes, make_pdf_bytes

POLICY_TEXT = (
    "Acme Corporation employee handbook. "
    "The company's leave policy grants employees 20 paid leaves annually. "
    "Unused leaves may be carried forward for one calendar year."
)


def test_pdf_upload(client):
    files = {"file": ("company_policy.pdf", make_pdf_bytes(POLICY_TEXT), "application/pdf")}
    response = client.post("/api/v1/documents/upload", files=files)
    assert response.status_code == 201, response.text
    payload = response.json()
    assert payload["success"] is True
    assert payload["filename"] == "company_policy.pdf"
    assert payload["page_count"] >= 1
    assert payload["chunk_count"] >= 1
    assert payload["status"] == "ready"


def test_docx_upload(client):
    files = {
        "file": (
            "handbook.docx",
            make_docx_bytes(POLICY_TEXT),
            "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
        )
    }
    response = client.post("/api/v1/documents/upload", files=files)
    assert response.status_code == 201, response.text
    assert response.json()["chunk_count"] >= 1


def test_invalid_file_upload(client):
    files = {"file": ("notes.txt", b"hello world this is not a document", "text/plain")}
    response = client.post("/api/v1/documents/upload", files=files)
    assert response.status_code == 400
    assert response.json()["success"] is False


def test_empty_document_handling(client):
    files = {"file": ("blank.pdf", make_empty_pdf_bytes(), "application/pdf")}
    response = client.post("/api/v1/documents/upload", files=files)
    assert response.status_code == 422
    assert "usable text" in response.json()["message"].lower() or "no" in response.json()["message"].lower()


def test_empty_bytes_rejected(client):
    files = {"file": ("empty.pdf", b"", "application/pdf")}
    response = client.post("/api/v1/documents/upload", files=files)
    assert response.status_code == 400


def test_document_listing_and_detail(client):
    files = {"file": ("company_policy.pdf", make_pdf_bytes(POLICY_TEXT), "application/pdf")}
    uploaded = client.post("/api/v1/documents/upload", files=files).json()
    listing = client.get("/api/v1/documents")
    assert listing.status_code == 200
    body = listing.json()
    assert body["count"] >= 1
    assert any(doc["document_id"] == uploaded["document_id"] for doc in body["documents"])

    detail = client.get(f"/api/v1/documents/{uploaded['document_id']}")
    assert detail.status_code == 200
    assert detail.json()["filename"] == "company_policy.pdf"


def test_missing_document(client):
    response = client.get("/api/v1/documents/00000000-0000-0000-0000-000000000000")
    assert response.status_code == 404


def test_document_deletion(client):
    files = {"file": ("company_policy.pdf", make_pdf_bytes(POLICY_TEXT), "application/pdf")}
    uploaded = client.post("/api/v1/documents/upload", files=files).json()
    doc_id = uploaded["document_id"]
    deleted = client.delete(f"/api/v1/documents/{doc_id}")
    assert deleted.status_code == 200
    assert client.get(f"/api/v1/documents/{doc_id}").status_code == 404
    listing = client.get("/api/v1/documents").json()
    assert all(doc["document_id"] != doc_id for doc in listing["documents"])


def test_stats(client):
    files = {"file": ("company_policy.pdf", make_pdf_bytes(POLICY_TEXT), "application/pdf")}
    client.post("/api/v1/documents/upload", files=files)
    response = client.get("/api/v1/stats")
    assert response.status_code == 200
    payload = response.json()
    assert payload["documents"] >= 1
    assert payload["chunks"] >= 1
    assert payload["index_vectors"] >= 1
