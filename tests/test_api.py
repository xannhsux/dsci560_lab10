"""Integration checks against a real HTTP server and isolated SQLite database."""
import httpx
import pytest

from benchmarks.common import running_api

@pytest.fixture(scope="module")
def api():
    with running_api() as base_url:
        with httpx.Client(base_url=base_url, timeout=10) as client:
            yield client

def test_frontend_and_api_are_both_reachable(api):
    assert api.get("/").status_code == 200
    response = api.get("/api/messages")
    assert response.status_code == 200
    assert isinstance(response.json()["messages"], list)

def test_registration_login_and_persistent_message(api):
    credentials = {"username": "integration_user", "password": "test-password"}
    signup = api.post("/api/signup", json=credentials)
    assert signup.status_code == 200, signup.text
    assert api.post("/api/signup", json=credentials).status_code == 400
    bad = api.post("/api/login", json={**credentials, "password": "incorrect"})
    assert bad.status_code == 401
    login = api.post("/api/login", json=credentials)
    assert login.status_code == 200
    headers = {"Authorization": "Bearer " + login.json()["token"]}
    sent = api.post("/api/messages", json={"content": "Integration test message"}, headers=headers)
    assert sent.status_code == 200, sent.text
    messages = api.get("/api/messages").json()["messages"]
    assert any(m["id"] == sent.json()["id"] and m["content"] == "Integration test message"
               and m["username"] == credentials["username"] for m in messages)

def test_message_write_requires_valid_auth(api):
    assert api.post("/api/messages", json={"content": "blocked"}).status_code in (401, 403)
    assert api.post("/api/messages", json={"content": "blocked"},
                    headers={"Authorization": "Bearer invalid"}).status_code == 401
