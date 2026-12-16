"""Locust load tests for DocuMind AI.

Run from the project root after the API is serving:

    locust -f load_tests/locustfile.py --host http://127.0.0.1:8000
"""

from locust import HttpUser, between, task


class DocuMindUser(HttpUser):
    wait_time = between(0.5, 2.0)

    @task(5)
    def health(self) -> None:
        self.client.get("/health", name="GET /health")

    @task(3)
    def stats(self) -> None:
        self.client.get("/api/v1/stats", name="GET /stats")

    @task(2)
    def list_documents(self) -> None:
        self.client.get("/api/v1/documents", name="GET /documents")

    @task(1)
    def ask(self) -> None:
        self.client.post(
            "/api/v1/ask",
            json={"question": "What is the company's leave policy?"},
            name="POST /ask",
        )
