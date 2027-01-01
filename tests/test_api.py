import sys
from io import BytesIO

import pytest
from PIL import Image

sys.path.insert(0, "src")

from api.auth.middleware import AuthContext, require_auth
from api.auth.tiers import get_tier
from api.main import app


async def override_require_auth():
    return AuthContext(
        key_id="test-key",
        name="test-key",
        tier=get_tier("free"),
        rate_limit_state={}
    )


@pytest.fixture(autouse=True)
def without_auth(monkeypatch):
    """Only for the tests in this file. Other files must see the real check."""
    monkeypatch.setitem(app.dependency_overrides, require_auth, override_require_auth)


def _jpeg(size=(64,64)):
    buf = BytesIO()
    Image.new("RGB", size, (100,150,200)).save(buf, format="JPEG")
    return buf.getvalue()

def test_health():
    from fastapi.testclient import TestClient
    r = TestClient(app).get("/api/health")
    assert r.status_code == 200 and r.json()["status"] == "ok"

def test_predict_no_model_503():
    from fastapi.testclient import TestClient
    app.state.predictor = None
    r = TestClient(app).post("/api/predict/image",
                              files={"file":("t.jpg",_jpeg(),"image/jpeg")})
    assert r.status_code == 503

def test_predict_too_large_413():
    from fastapi.testclient import TestClient
    app.state.predictor = object()
    r = TestClient(app).post("/api/predict/image",
                              files={"file":("big.jpg",b"x"*(11*1024*1024),"image/jpeg")})
    assert r.status_code == 413

def test_predict_wrong_type_415():
    from fastapi.testclient import TestClient
    app.state.predictor = object()
    r = TestClient(app).post("/api/predict/image",
                              files={"file":("f.pdf",b"%PDF","application/pdf")})
    assert r.status_code == 415
