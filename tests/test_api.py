from fastapi.testclient import TestClient
from backend.app.main import app

client = TestClient(app)

def test_health():
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["status"] == "ok"

def test_auth_and_analysis():
    email = "test_insightai@example.com"
    client.post("/api/v1/auth/register", json={"email":email,"password":"StrongPass123"})
    login = client.post("/api/v1/auth/login", json={"email":email,"password":"StrongPass123"})
    assert login.status_code == 200
    token = login.json()["access_token"]
    headers = {"Authorization":f"Bearer {token}"}
    me = client.get("/api/v1/auth/me",headers=headers)
    assert me.status_code == 200
    result = client.post("/api/v1/analyze",headers=headers,json={"text":"My refund has not arrived and I am unhappy"})
    assert result.status_code == 200
    assert "sentiment" in result.json()
