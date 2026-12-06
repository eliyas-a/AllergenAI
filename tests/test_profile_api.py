import pytest
from fastapi.testclient import TestClient

import db
from main import app

client = TestClient(app)


@pytest.fixture(autouse=True)
def temp_db(tmp_path, monkeypatch):
    monkeypatch.setattr(db, "DB_PATH", tmp_path / "test.db")
    db.init_db()


def test_get_empty_profile():
    data = client.get("/api/profile").json()
    assert data == {"success": True, "allergens": []}

def test_post_then_get():
    response = client.post("/api/profile", json={"name": "Apple", "is_custom": True})
    assert response.status_code == 200
    assert client.get("/api/profile").json()["allergens"] == [
        {"name": "apple", "is_custom": True}
    ]

def test_post_empty_name():
    response = client.post("/api/profile", json={"name": "", "is_custom": True})
    assert response.status_code == 400
    assert response.json()["error"]["code"] == "INVALID_NAME"

def test_post_name_too_long():
    response = client.post("/api/profile", json={"name": "a" * 51, "is_custom": True})
    assert response.json()["error"]["code"] == "INVALID_NAME"

def test_post_duplicate():
    client.post("/api/profile", json={"name": "apple", "is_custom": True})
    response = client.post("/api/profile", json={"name": "apple", "is_custom": True})
    assert response.status_code == 409
    assert response.json()["error"]["code"] == "DUPLICATE"

def test_post_bad_body():
    response = client.post("/api/profile", content="not json")
    assert response.json()["error"]["code"] == "INVALID_BODY"

def test_post_is_custom_wrong_type():
    response = client.post("/api/profile", json={"name": "apple", "is_custom": "yes"})
    assert response.json()["error"]["code"] == "INVALID_BODY"

def test_delete_with_space_in_name():
    client.post("/api/profile", json={"name": "tree nuts", "is_custom": False})
    response = client.delete("/api/profile/tree%20nuts")
    assert response.status_code == 200
    assert response.json()["allergens"] == []

def test_delete_missing():
    response = client.delete("/api/profile/banana")
    assert response.status_code == 404