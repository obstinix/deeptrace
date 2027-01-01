"""Every kind of failure answers in the same form, and none gives away server details."""
import io
import json
from pathlib import Path

import api.main as main
import pytest
from api.auth.middleware import AuthContext, require_auth
from api.auth.tiers import get_tier
from fastapi.testclient import TestClient
from PIL import Image


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setattr(main.app, "dependency_overrides", {})
    return TestClient(main.app, raise_server_exceptions=False)


@pytest.fixture
def admin(client, monkeypatch):
    async def caller():
        return AuthContext(key_id="test", name="test", tier=get_tier("admin"), rate_limit_state={})

    monkeypatch.setitem(main.app.dependency_overrides, require_auth, caller)
    return client


def error(response, status, code):
    assert response.status_code == status
    body = response.json()
    assert set(body) == {"error"} and set(body["error"]) == {"code", "message", "hint"}
    assert body["error"]["code"] == code and all(body["error"].values())
    return body["error"]["message"]


PUBLIC = {"/", "/index.html", "/webhooks", "/webhooks.html", "/docs", "/docs/oauth2-redirect", "/redoc", "/openapi.json", "/api/health", "/api/config"}


def test_every_route_needs_a_key_unless_it_is_listed_as_public(client):
    routes = [(method, route.path) for route in main.app.routes for method in getattr(route, "methods", ())
              if method not in ("HEAD", "OPTIONS") and route.path not in PUBLIC]
    assert len(routes) > 15
    for method, path in routes:
        response = client.request(method, path.replace("{job_id}", "x").replace("{key_id}", "x"))
        error(response, 401, "unauthorized")
        assert response.headers["WWW-Authenticate"] == "ApiKey"


def test_unknown_address_and_method(client):
    error(client.get("/api/nothing-here"), 404, "not_found")
    error(client.put("/api/health"), 405, "method_not_allowed")


def test_invalid_parameter_is_named_but_not_repeated(admin):
    message = error(admin.get("/api/keys/me/usage", params={"days": "secret-value"}), 422, "invalid_request")
    assert "query.days" in message and "secret-value" not in message


def test_photo_without_a_face(admin, monkeypatch):
    monkeypatch.setattr(main, "_ensure_model_loaded", lambda arch: None)
    monkeypatch.setitem(main.MODEL_REGISTRY[main.DEFAULT_MODEL], "loaded", True)
    monkeypatch.setattr(main.app.state, "predictor", True)
    picture = io.BytesIO()
    Image.new("RGB", (320, 240), "grey").save(picture, "PNG")
    response = admin.post("/api/predict/image", files={"file": ("grey.png", picture.getvalue(), "image/png")})
    error(response, 422, "no_face")


def test_a_crash_does_not_show_its_cause(admin, monkeypatch):
    def broken():
        raise RuntimeError("C:/private/path")

    monkeypatch.setattr(main, "get_all", broken)
    response = admin.get("/api/metrics")
    error(response, 500, "server_error")
    assert "private" not in response.text


def test_every_recorded_error_is_documented():
    data = Path(__file__).parents[1] / "site" / "src" / "data"
    spec = json.loads((data / "openapi.json").read_text(encoding="utf-8"))
    recorded = json.loads((data / "responses.json").read_text(encoding="utf-8"))["cases"]
    for name, cases in recorded.items():
        method, path = name.split(" ")
        documented = spec["paths"][path][method.lower()]["x-errors"]
        for case in cases:
            if case["status"] >= 400:
                code = case["body"]["error"]["code"]
                assert code in documented, f"{name} can answer {code}"
                assert spec["x-error-codes"][code]["status"] == case["status"]
