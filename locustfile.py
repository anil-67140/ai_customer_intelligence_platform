"""Load test: locust -H http://127.0.0.1:8000  (raise RATE_LIMIT in .env first)."""
import uuid
from locust import HttpUser, between, task

class Customer(HttpUser):
    wait_time = between(1, 3)

    def on_start(self):
        body = {"email": f"{uuid.uuid4().hex}@example.com", "password": "LoadTest123!", "full_name": "Load Test"}
        self.client.post("/api/v1/auth/register", json=body)
        token = self.client.post("/api/v1/auth/login", json=body).json()["access_token"]
        self.client.headers["Authorization"] = f"Bearer {token}"

    @task
    def analyze(self):
        self.client.post("/api/v1/analyze", json={"text": "where is my order"})
