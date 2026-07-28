import sys
from pathlib import Path
root_dir = str(Path(__file__).parent.parent)
sys.path.insert(0, root_dir)

from fastapi.testclient import TestClient
from src.api import app

client = TestClient(app)

def test_root():
    response = client.get("/")
    assert response.status_code == 200
    data = response.json()
    assert data["service"] == "Cost-Efficient RAG Application"
    assert data["vector_store"] == "LanceDB (Embedded)"

def test_health():
    response = client.get("/health")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "healthy"
    assert "vector_count" in data

def test_stats():
    response = client.get("/stats")
    assert response.status_code == 200
    data = response.json()
    assert "vector_count" in data

def test_ingest_idempotency():
    req_data = {
        "file_path": "data/raw_documents/cloud_architecture.md",
        "category": "cloud",
        "chunk_size": 500,
        "chunk_overlap": 50
    }

    # Run first ingestion
    res1 = client.post("/ingest", json=req_data)
    assert res1.status_code == 200
    d1 = res1.json()
    assert d1["status"] == "success"

    # Run second ingestion with same file - should skip all duplicate chunks!
    res2 = client.post("/ingest", json=req_data)
    assert res2.status_code == 200
    d2 = res2.json()
    assert d2["status"] == "success"
    assert d2["new_chunks_ingested"] == 0
    assert d2["duplicate_chunks_skipped"] == d1["total_chunks"]

def test_query_valid():
    req_data = {
        "query": "What is the monthly cost of a managed vector database?",
        "top_k": 3,
        "similarity_threshold": 0.15
    }
    res = client.post("/query", json=req_data)
    assert res.status_code == 200
    data = res.json()
    assert data["query"] == req_data["query"]
    assert len(data["retrieved_chunks"]) > 0
    assert not data["fallback_triggered"]
    assert "metrics" in data

def test_query_fallback():
    req_data = {
        "query": "Who won the World Cup in 1970?",
        "top_k": 3,
        "similarity_threshold": 0.50
    }
    res = client.post("/query", json=req_data)
    assert res.status_code == 200
    data = res.json()
    assert data["fallback_triggered"]
    assert "I do not have sufficient information" in data["answer"]

if __name__ == "__main__":
    print("Running API integration unit tests...")
    test_root()
    test_health()
    test_stats()
    test_ingest_idempotency()
    test_query_valid()
    test_query_fallback()
    print("ALL API TESTS PASSED SUCCESSFULLY!")
