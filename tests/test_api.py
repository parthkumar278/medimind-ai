import pytest
from fastapi.testclient import TestClient
from api import app

client = TestClient(app)

def test_api_root():
    response = client.get("/")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "online"
    assert "version" in data

def test_api_health():
    response = client.get("/health")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] in ["healthy", "degraded"]
    assert "vectorstore_status" in data

def test_api_query_validation_empty_prompt():
    response = client.post("/api/v1/query", json={"question": "   "})
    assert response.status_code == 400
