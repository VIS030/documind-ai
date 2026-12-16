"""Offline retrieval evaluation for DocuMind AI.

Computes Recall@K and MRR when ground-truth terms are provided.
This script does not invent scores; it prints metrics from the current run.
"""

from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tests.conftest import make_pdf_bytes  # noqa: E402


def recall_at_k(retrieved_texts: list[str], terms: list[str], k: int) -> float:
    if not terms:
        return 1.0 if not retrieved_texts else 1.0
    window = retrieved_texts[:k]
    blob = " ".join(window).lower()
    hits = sum(1 for term in terms if term.lower() in blob)
    return hits / len(terms)


def mrr(retrieved_texts: list[str], terms: list[str]) -> float:
    if not terms:
        return 0.0
    for rank, text in enumerate(retrieved_texts, start=1):
        lowered = text.lower()
        if any(term.lower() in lowered for term in terms):
            return 1.0 / rank
    return 0.0


def main() -> None:
    dataset_path = Path(__file__).with_name("evaluation_dataset.json")
    dataset = json.loads(dataset_path.read_text(encoding="utf-8"))

    from app.core.config import get_settings
    from app.main import create_app, create_container
    from app.services.llm_service import LLMService
    from fastapi.testclient import TestClient

    with tempfile.TemporaryDirectory() as tmp:
        import os

        os.environ["TESTING"] = "true"
        os.environ["STORAGE_DIR"] = tmp
        os.environ["SIMILARITY_THRESHOLD"] = "0.05"
        get_settings.cache_clear()
        application = create_app()
        container = create_container()
        container.llm = LLMService(container.settings, generate_fn=lambda prompt: "stub")
        application.state.container = container

        from app.database.connection import dispose_engine

        try:
            with TestClient(application) as client:
                uploaded: dict[str, str] = {}
                for case in dataset["cases"]:
                    name = case["filename"]
                    if name in uploaded:
                        continue
                    files = {"file": (name, make_pdf_bytes(case["page_text"]), "application/pdf")}
                    response = client.post("/api/v1/documents/upload", files=files)
                    response.raise_for_status()
                    uploaded[name] = response.json()["document_id"]

                k = 4
                recalls: list[float] = []
                mrrs: list[float] = []
                print("case_id,recall@k,mrr,chunks")
                for case in dataset["cases"]:
                    payload = client.post("/api/v1/ask", json={"question": case["question"], "top_k": k}).json()
                    texts = [chunk["text"] for chunk in payload.get("retrieved_chunks", [])]
                    if case.get("expected_unanswerable"):
                        ok = payload["retrieval"]["chunks_retrieved"] == 0 or "not found" in payload["answer"].lower()
                        print(f"{case['id']},unanswerable_ok={ok},chunks={payload['retrieval']['chunks_retrieved']}")
                        continue
                    rec = recall_at_k(texts, case["relevant_terms"], k)
                    rank = mrr(texts, case["relevant_terms"])
                    recalls.append(rec)
                    mrrs.append(rank)
                    print(f"{case['id']},{rec:.3f},{rank:.3f},{len(texts)}")

                if recalls:
                    print("---")
                    print(f"Mean Recall@{k}: {sum(recalls) / len(recalls):.3f}")
                    print(f"Mean MRR: {sum(mrrs) / len(mrrs):.3f}")
                    print("Interpret Recall@K as the fraction of required terms found in the top-K chunks.")
                    print("Interpret MRR as how highly the first relevant chunk is ranked (1.0 is best).")
        finally:
            dispose_engine()


if __name__ == "__main__":
    main()
