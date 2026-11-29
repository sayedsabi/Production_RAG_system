
from fastapi.testclient import TestClient

from src.api import main as api


def test_health_endpoint():
    client = TestClient(api.app)

    response = client.get("/health")

    assert response.status_code == 200
    assert response.json()["status"] == "healthy"
    assert "collection_count" in response.json()


def test_query_endpoint(monkeypatch):

    # Prevent startup from loading the real BM25 index
    monkeypatch.setattr(
        api,
        "load_bm25_index",
        lambda: None
    )

    # Mock BM25 retrieval
    class MockBM25:
        def search(self, query, top_k=3):
            return [
                {
                    "chunk_id": "api_security_0",
                    "document_id": "api_security",
                    "source": "data/raw/api_security.md",
                    "chunk_index": 0,
                    "text": "Access tokens expire after 15 minutes."
                }
            ]

    monkeypatch.setattr(api, "bm25", MockBM25())

    # Mock embedding
    monkeypatch.setattr(
        api.embedder,
        "embed_query",
        lambda question: [0.1, 0.2, 0.3]
    )

    # Mock ChromaDB
    monkeypatch.setattr(
        api.vector_store,
        "search",
        lambda **kwargs: {
            "ids": [["api_security_0"]],
            "documents": [
                ["Access tokens expire after 15 minutes."]
            ],
            "metadatas": [[
                {
                    "document_id": "api_security",
                    "source": "data/raw/api_security.md",
                    "chunk_index": 0
                }
            ]],
            "distances": [[0.1]]
        }
    )

    # Mock reranker
    monkeypatch.setattr(
        api.reranker,
        "rerank",
        lambda query, chunks, top_k=3: chunks[:top_k]
    )

    # Mock LLM generation
    monkeypatch.setattr(
        api.rag_chain,
        "generate_answer",
        lambda question, chunks: {
            "answer": "Access tokens expire after 15 minutes.",
            "sources": [
                {
                    "source": "data/raw/api_security.md",
                    "chunk_id": "api_security_0"
                }
            ]
        }
    )

    client = TestClient(api.app)

    response = client.post(
        "/query",
        json={
            "question": "How long do access tokens last?",
            "top_k": 3
        }
    )

    assert response.status_code == 200

    data = response.json()

    assert data["question"] == "How long do access tokens last?"
    assert "15 minutes" in data["answer"]
    assert len(data["sources"]) == 1
    assert data["retrieved_chunks"] == 1


def test_query_rejects_empty_question():

    client = TestClient(api.app)

    response = client.post(
        "/query",
        json={
            "question": "",
            "top_k": 3
        }
    )

    assert response.status_code == 422


def test_query_rejects_invalid_top_k():

    client = TestClient(api.app)

    response = client.post(
        "/query",
        json={
            "question": "Explain RAG",
            "top_k": 0
        }
    )

    assert response.status_code == 422


def test_ingestion_endpoint(monkeypatch):

    monkeypatch.setattr(
        api,
        "run_incremental_ingestion",
        lambda: None
    )

    monkeypatch.setattr(
        api,
        "load_bm25_index",
        lambda: None
    )

    client = TestClient(api.app)

    response = client.post("/ingest")

    assert response.status_code == 200
    assert "completed" in response.json()["message"].lower()
