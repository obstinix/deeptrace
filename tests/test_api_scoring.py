"""The API gives the same score as training code and the library, with the right label."""
import io
import json

import api.main as main
import numpy as np
import pytest
import torch
from api.auth.middleware import AuthContext, require_auth
from api.auth.tiers import get_tier
from fastapi.testclient import TestClient
from PIL import Image
from training.evaluate import predict_logits

from deepfake_recognition.checkpoint import file_sha256, load_model, save_checkpoint
from deepfake_recognition.data.manifest import ManifestDataset, Row, write_manifest
from deepfake_recognition.inference.predictor import Predictor
from deepfake_recognition.labels import FAKE, REAL, p_fake_from_logits
from deepfake_recognition.preprocess import save_crop, to_tensor
from deepfake_recognition.utils import model_factory
from deepfake_recognition.utils.explainability.router import get_explanation
from tests.conftest import ARCH, TinyNet, drawn_photo


def png(image: Image.Image) -> bytes:
    buffer = io.BytesIO()
    image.save(buffer, "PNG")
    return buffer.getvalue()


@pytest.fixture
def client(monkeypatch, tiny_factory):
    """The real app with an admin caller and no rate limit."""
    async def admin():
        return AuthContext(key_id="test", name="test", tier=get_tier("admin"), rate_limit_state={})

    monkeypatch.setitem(main.app.dependency_overrides, require_auth, admin)
    monkeypatch.setattr(main.limiter, "enabled", False)
    monkeypatch.setattr(main.app.state, "predictor", True)
    for arch in main.MODEL_REGISTRY:
        monkeypatch.setitem(main.MODEL_REGISTRY, arch, {
            "model": None, "loaded": False, "checkpoint": "", "params": 0, "error": None, "sha256": None, "thresholds": None})
        monkeypatch.setitem(main.SUPPORTED_ARCHITECTURES, arch, "missing.pth")
        monkeypatch.setitem(main.CALIBRATION_REGISTRY, arch, None)
    return TestClient(main.app)


@pytest.fixture
def use_checkpoint(monkeypatch):
    return lambda path: monkeypatch.setitem(main.SUPPORTED_ARCHITECTURES, ARCH, str(path))


def post(client, route, image, **params):
    return client.post(route, params={"model": ARCH, **params}, files={"file": ("photo.png", png(image), "image/png")})


@pytest.fixture(scope="module")
def trained(tmp_path_factory, faces):
    """TinyNet memorises 20 drawn photos through the real data path: crop, JPEG, manifest, dataset."""
    tmp_path = tmp_path_factory.mktemp("trained")
    photos, rows = {}, []
    for i in range(20):
        fake = i % 2 == 1
        photo = drawn_photo(i, fake)
        _, (crop,) = faces.process(photo)
        r = Row(f"toy/{i:02d}.jpg", "fake" if fake else "real", "drawn", str(i), (), "train")
        save_crop(crop, tmp_path / r.path)
        photos[i], rows = (photo, FAKE if fake else REAL), [*rows, r]
    write_manifest(tmp_path / "manifests" / "toy.csv", rows)
    dataset = ManifestDataset(tmp_path / "manifests" / "toy.csv", "train", 224)
    torch.manual_seed(0)
    model = TinyNet()
    x = torch.stack([dataset[i][0] for i in range(20)])
    y = torch.tensor(dataset.targets())
    optimiser = torch.optim.Adam(model.parameters(), lr=3e-3)
    for _ in range(80):
        optimiser.zero_grad()
        torch.nn.functional.cross_entropy(model(x), y).backward()
        optimiser.step()
    model.eval()
    with torch.no_grad():
        assert (model(x).argmax(dim=1) == y).all(), "the test model did not memorise its images"
    path = tmp_path / "best.pth"
    save_checkpoint(path, model, ARCH)
    return path, photos


def test_known_images_get_the_right_label_through_the_api(client, trained, use_checkpoint):
    path, photos = trained
    use_checkpoint(path)
    for i, (photo, target) in photos.items():
        response = post(client, "/api/predict/image", photo)
        assert response.status_code == 200, response.text
        body = response.json()
        assert body["prediction"] == ("fake" if target == FAKE else "real"), i
        assert (body["probabilities"]["fake"] > 0.5) == (target == FAKE)


def test_same_score_from_training_code_predictor_and_api(client, trained, use_checkpoint, faces, tmp_path):
    path, photos = trained
    # Soften the scores. Near 0 and 1 even different inputs would seem to agree.
    model, _ = load_model(path)
    with torch.no_grad():
        for parameter in model.classifier.parameters():
            parameter /= 8
    path = tmp_path / "soft.pth"
    save_checkpoint(path, model, ARCH)
    use_checkpoint(path)
    predictor = Predictor.from_checkpoint(path, device="cpu")
    rows = []
    for i in (0, 1, 6, 9):
        _, (crop,) = faces.process(photos[i][0])
        rows.append(Row(f"lossless/{i:02d}.png", "real", "drawn", str(i), (), "test"))
        (tmp_path / "lossless").mkdir(exist_ok=True)
        crop.save(tmp_path / rows[-1].path)
    write_manifest(tmp_path / "manifests" / "lossless.csv", rows)
    dataset = ManifestDataset(tmp_path / "manifests" / "lossless.csv", "test", 224)
    training = p_fake_from_logits(predict_logits(predictor.model, dataset, "cpu"))
    for r, expected in zip(dataset.rows, training):
        photo = photos[int(r.video_id)][0]
        library = predictor.predict_pil(photo)["prob_fake"]
        api = post(client, "/api/predict/image", photo).json()["probabilities"]["fake"]
        assert library == pytest.approx(expected, abs=1e-4)
        assert api == pytest.approx(expected, abs=1e-4)
    assert np.ptp(training) > 0.1 and 0.02 < training.min() and training.max() < 0.98, training


@pytest.mark.parametrize("route", ["/api/predict/image", "/api/predict/group", "/api/predict/ensemble", "/api/compare"])
def test_photo_without_a_face_is_not_scored(client, trained, use_checkpoint, route):
    use_checkpoint(trained[0])
    main._ensure_model_loaded(ARCH)
    response = post(client, route, Image.open("tests/fixtures/group_noface.jpg"))
    assert response.status_code == 422 and "No face found" in response.json()["error"]["message"]


def test_group_ensemble_and_compare_score_every_face(client, trained, use_checkpoint):
    use_checkpoint(trained[0])
    main._ensure_model_loaded(ARCH)
    photo = Image.open("tests/fixtures/group_6face.jpg")
    group, ensemble = (post(client, r, photo, max_faces=10) for r in ("/api/predict/group", "/api/predict/ensemble"))
    assert group.status_code == ensemble.status_code == 200, (group.text[:300], ensemble.text[:300])
    assert len(group.json()["face_results"]) == len(ensemble.json()["face_results"]) == 6
    compare = post(client, "/api/compare", photo, max_faces=10)
    assert compare.status_code == 200 and len(compare.json()["models"][ARCH]["face_results"]) == 6


def test_video(client, trained, use_checkpoint, toy_video):
    path, photos = trained
    use_checkpoint(path)

    def send(image):
        return client.post("/api/predict/video/sync", params={"model": ARCH, "sample_frames": 3},
                           files={"file": ("clip.mp4", toy_video(image), "video/mp4")})

    response = send(photos[0][0])
    assert response.status_code == 200, response.text
    assert response.json()["visual_result"]["frames_analysed"] == 3
    assert send(Image.open("tests/fixtures/group_noface.jpg")).status_code == 422


def test_checkpoint_without_label_order_is_refused_with_the_reason(client, tmp_path, use_checkpoint):
    torch.save({"epoch": 1, "model_state_dict": TinyNet().state_dict()}, tmp_path / "old.pth")
    use_checkpoint(tmp_path / "old.pth")
    response = post(client, "/api/predict/image", drawn_photo(0, False))
    assert response.status_code == 503 and "Retrain the model" in response.json()["error"]["message"]


def test_heatmap_with_the_real_architecture(tmp_path, faces):
    model = model_factory.build_model(ARCH)
    save_checkpoint(tmp_path / "b0.pth", model, ARCH)
    net, _ = load_model(tmp_path / "b0.pth")
    _, (crop,) = faces.process(drawn_photo(0, False))
    image, meta = get_explanation(net, ARCH, to_tensor(crop, 224).unsqueeze(0), crop)
    assert image.startswith("data:image/png;base64,") and meta["method"] == "grad_cam"


def test_three_outcomes_only_with_thresholds_for_this_checkpoint(client, trained, use_checkpoint, tmp_path):
    source, photos = trained
    path = tmp_path / "best.pth"
    path.write_bytes(source.read_bytes())
    use_checkpoint(path)
    limits = {"real_below": 0.3, "fake_above": 0.7}

    def outcomes(thresholds):
        (tmp_path / "thresholds.json").write_text(json.dumps(thresholds))
        main.MODEL_REGISTRY[ARCH]["loaded"] = False
        return [post(client, "/api/predict/image", photos[i][0]).json() for i in (0, 1)]

    good = outcomes({**limits, "checkpoint_sha256": file_sha256(path)})
    assert [b["outcome"] for b in good] == ["likely_real", "likely_fake"]
    assert good[0]["model"] == {"architecture": ARCH, "sha256": file_sha256(path), "thresholds": limits}
    assert [b["outcome"] for b in outcomes({**limits, "checkpoint_sha256": "other"})] == [None, None]
    assert [main._outcome(p, limits) for p in (0.29, 0.3, 0.69, 0.7)] == [
        "likely_real", "inconclusive", "inconclusive", "likely_fake"]


def test_a_temperature_from_another_checkpoint_is_not_used(client, trained, use_checkpoint, tmp_path):
    path = tmp_path / "best.pth"
    path.write_bytes(trained[0].read_bytes())
    use_checkpoint(path)
    for sha, used in (("other", False), (file_sha256(path), True)):
        (tmp_path / "temperature.json").write_text(json.dumps({"temperature": 2.0, "checkpoint_sha256": sha}))
        main.MODEL_REGISTRY[ARCH]["loaded"] = False
        body = post(client, "/api/predict/image", trained[1][0][0]).json()
        assert body["calibration"]["calibrated"] is used


def test_model_and_metric_routes_need_a_key(monkeypatch):
    monkeypatch.setattr(main.app, "dependency_overrides", {})
    client = TestClient(main.app)
    assert client.get("/api/models").status_code == 401
    assert client.get("/api/metrics").status_code == 401
    assert client.post("/api/model/load", json={"architecture": ARCH}).status_code == 401
    assert "key_db_path" not in client.get("/api/health").json()
    preflight = client.options("/api/keys/x", headers={"Origin": "http://localhost:8000", "Access-Control-Request-Method": "DELETE"})
    assert preflight.status_code == 200 and "DELETE" in preflight.headers["access-control-allow-methods"]


def test_loading_a_model_is_for_admins(client, monkeypatch):
    async def free():
        return AuthContext(key_id="t", name="t", tier=get_tier("free"), rate_limit_state={})

    monkeypatch.setitem(main.app.dependency_overrides, require_auth, free)
    assert client.post("/api/model/load", json={"architecture": ARCH}).status_code == 403
    assert client.get("/api/models").status_code == 200


def test_audio_says_it_is_not_available(client):
    response = client.post("/api/predict/audio", files={"file": ("a.wav", b"RIFF", "audio/wav")})
    assert response.status_code == 503 and "no trained audio model" in response.json()["error"]["message"]


def test_video_jobs_belong_to_the_key_that_sent_them(client, monkeypatch):
    class FakeRedis:
        meta = {f"deeptrace:job:{j}:meta": json.dumps({"job_id": j, "status": "pending", "filename": f"{j}.mp4", "options": {"submitted_by": k}})
                for j, k in (("a1", "alice"), ("b1", "bob"), ("a2", "alice"))}

        def get(self, key):
            return self.meta.get(key)

        def set(self, key, value, **_):
            self.meta = {**self.meta, key: value}

        def lrange(self, *_):
            return []

        def zrevrange(self, _key, start, stop):
            return ["a2", "b1", "a1"]

    redis = FakeRedis()
    monkeypatch.setattr(main._job_store, "_r", lambda: redis)

    def call(who, tier, method, path):
        async def caller():
            return AuthContext(key_id=who, name=who, tier=get_tier(tier), rate_limit_state={})
        monkeypatch.setitem(main.app.dependency_overrides, require_auth, caller)
        return client.request(method, path)

    assert [j["job_id"] for j in call("alice", "free", "GET", "/api/jobs?limit=2").json()["jobs"]] == ["a2", "a1"]
    assert call("bob", "pro", "GET", "/api/jobs/b1").status_code == 200
    assert call("bob", "pro", "GET", "/api/jobs/a1").status_code == 404
    assert call("bob", "pro", "POST", "/api/jobs/a1/cancel").status_code == 404
    assert json.loads(redis.meta["deeptrace:job:a1:meta"])["status"] == "pending"
    assert len(call("root", "admin", "GET", "/api/jobs").json()["jobs"]) == 3
    assert call("alice", "free", "POST", "/api/jobs/a1/cancel").json()["status"] == "cancelled"
