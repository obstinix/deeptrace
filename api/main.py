"""FastAPI inference server for deepfake detection."""
import io
import os
import sys
import time
import uuid
from contextlib import asynccontextmanager, suppress
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

from fastapi import Depends, FastAPI, File, HTTPException, Query, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from slowapi import Limiter
from slowapi.util import get_remote_address

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))
sys.path.insert(0, str(Path(__file__).parent.parent))
from api import errors, schemas
from api.db import get_all, init_db
from api.middleware import track_metrics

if TYPE_CHECKING:
    from deepfake_recognition.audio.audio_pipeline import AudioResult

limiter = Limiter(key_func=get_remote_address)

# ── API auth imports ─────────────────────────────────────────────────────────
import base64

import redis
from celery.result import AsyncResult

# ── Celery + async job queue imports ─────────────────────────────────────────
from celery_app import celery_app as _celery_app
from kombu.exceptions import OperationalError
from worker import events
from worker import storage as _job_store
from worker.redis_url import broker_url

from api.auth.keys import create_key, get_usage, list_keys, revoke_key
from api.auth.keys import init_db as _init_key_db
from api.auth.middleware import (
    AuthContext,
    require_admin,
    require_auth,
    require_feature,
)
from api.webhooks import dispatcher as _webhooks
from api.webhooks import store as _webhook_store
from api.webhooks.routes import router as _webhook_routes
from deepfake_recognition.utils.explainability.explainability_cache import ExplainCache

DEVICE = "cpu"
VERSION = "0.1.0"

from deepfake_recognition.architectures import DEFAULT_ARCHITECTURE as DEFAULT_MODEL
from deepfake_recognition.architectures import IMAGE_SIZES, SUPPORTED_ARCHITECTURES
from deepfake_recognition.utils.outcomes import load_thresholds as _load_thresholds
from deepfake_recognition.utils.outcomes import outcome as _outcome


# ── Lazy Proxy Implementation ────────────────────────────────────────────────
class LazyProxy:
    def __init__(self, init_fn):
        self._init_fn = init_fn
        self._obj = None

    def _get_obj(self):
        if self._obj is None:
            self._obj = self._init_fn()
        return self._obj

    def __getattr__(self, name):
        return getattr(self._get_obj(), name)

    def __setattr__(self, name, value):
        if name in ("_init_fn", "_obj"):
            super().__setattr__(name, value)
        else:
            setattr(self._get_obj(), name, value)

# ── Lazy Singletons ──────────────────────────────────────────────────────────
def _init_audio_pipeline():
    import torch

    from deepfake_recognition.audio.audio_pipeline import AudioPipeline
    return AudioPipeline(
        checkpoint_path="checkpoints/aasist/best.pth",
        device=torch.device("cpu"),
        aggregate="mean",
    )
AUDIO_PIPELINE = LazyProxy(_init_audio_pipeline)

def _init_ensemble():
    from deepfake_recognition.utils.ensemble import EnsembleScorer
    path = "checkpoints/ensemble/weights.json"
    if Path(path).exists():
        try:
            return EnsembleScorer(weights_path=path)
        except Exception:
            pass
    return EnsembleScorer(strategy="weighted_average")
ENSEMBLE = LazyProxy(_init_ensemble)

def _init_shap_explainer():
    import torch

    from deepfake_recognition.utils.explainability.shap_explainer import ShapExplainer
    explainer = ShapExplainer(
        n_background=50,
        n_evals=50,
        device=torch.device("cpu"),
    )
    import glob

    from PIL import Image as _PIL
    real_frames = sorted(glob.glob("data/*/val/real/*/*.jpg"))[:50]
    if real_frames:
        try:
            bg_images = [_PIL.open(p) for p in real_frames]
            explainer.set_background(bg_images)
            print(f"[shap] background populated with {len(bg_images)} images", flush=True)
        except Exception as bg_e:
            print(f"[shap] background population failed: {bg_e}", flush=True)
    else:
        print("[shap] no real frames found — using synthetic noise background", flush=True)
    return explainer
SHAP_EXPLAINER = LazyProxy(_init_shap_explainer)

def _init_face_pipeline():
    from deepfake_recognition.utils.face_pipeline import FacePipeline
    return FacePipeline()
FACE_PIPELINE = LazyProxy(_init_face_pipeline)

EXPLAIN_CACHE = ExplainCache(max_workers=2, ttl_seconds=300)


# Shared directory between API and Celery worker for uploaded video files
VIDEO_UPLOAD_DIR = Path(os.environ.get("DEEPTRACE_UPLOAD_DIR",
                                        "/tmp/deeptrace_jobs"))
VIDEO_UPLOAD_DIR.mkdir(parents=True, exist_ok=True)

# Registry of supported architectures and their active states
MODEL_REGISTRY: dict = {
    arch: {"model": None, "loaded": False, "checkpoint": ckpt, "params": 0, "error": None,
           "sha256": None, "thresholds": None}
    for arch, ckpt in SUPPORTED_ARCHITECTURES.items()
}

# ── Calibration registry — per-architecture temperature scalers ──────────────
CALIBRATION_REGISTRY: dict = {
    arch: None for arch in SUPPORTED_ARCHITECTURES
}

def _load_calibration(arch: str) -> bool:
    """Attempt to load temperature.json for the given architecture. Returns True on success."""
    from deepfake_recognition.utils.calibration import TemperatureScaler
    ckpt = MODEL_REGISTRY.get(arch, {}).get("checkpoint", "")
    if not ckpt:
        return False
    temp_path = Path(ckpt).parent / "temperature.json"
    if not temp_path.exists():
        print(f"[calibration] {arch}: no temperature.json found — using T=1.0")
        CALIBRATION_REGISTRY[arch] = None
        return False
    try:
        scaler = TemperatureScaler.load(str(temp_path), checkpoint=ckpt)
        CALIBRATION_REGISTRY[arch] = scaler
        print(f"[calibration] {arch}: loaded T={scaler.temperature:.4f} from {temp_path}")
        return True
    except Exception as e:
        print(f"[calibration] {arch}: failed to load — {e}")
        CALIBRATION_REGISTRY[arch] = None
        return False

def _calibrated_softmax(logits: Any, arch: str) -> Any:
    """Apply calibrated softmax (temperature scaling) if available, else raw softmax."""
    import torch
    scaler = CALIBRATION_REGISTRY.get(arch)
    if scaler is not None:
        return scaler.calibrate(logits)
    return torch.softmax(logits, dim=1)

def _collect_member_probs(crop: Any) -> dict[str, float]:
    """Calibrated p_fake of one aligned face crop from every loaded model."""
    import torch

    from deepfake_recognition.labels import p_fake
    results = {}
    for arch, entry in MODEL_REGISTRY.items():
        if not entry.get("loaded"):
            continue
        try:
            with torch.no_grad():
                logits = entry["model"](crop_to_tensor(crop, arch))
            results[arch] = round(float(p_fake(_calibrated_softmax(logits, arch))[0]), 4)
        except Exception as e:
            print(f"[ensemble] {arch} inference failed: {e}")
    return results





def _model_info(arch: str) -> dict:
    entry = MODEL_REGISTRY[arch]
    return {"architecture": arch, "sha256": entry["sha256"], "thresholds": entry["thresholds"]}


def _load_arch(architecture: str, checkpoint_path: str | None = None) -> bool:
    """Load or reload a single architecture into the registry. Returns True on success."""
    from deepfake_recognition.checkpoint import CheckpointError, file_sha256, load_model
    from deepfake_recognition.utils.model_factory import count_parameters
    arch  = architecture.lower()
    ckpt  = checkpoint_path or SUPPORTED_ARCHITECTURES[arch]
    entry = MODEL_REGISTRY[arch]
    try:
        net, _ = load_model(ckpt, DEVICE, architecture=arch)
    except CheckpointError as e:
        print(f"[registry] {arch}: {e}")
        entry.update(model=None, loaded=False, error=str(e))
        return False
    sha256 = file_sha256(ckpt)
    entry.update(model=net, loaded=True, checkpoint=ckpt, params=count_parameters(net), error=None,
                 sha256=sha256, thresholds=_load_thresholds(ckpt, sha256))
    print(f"[registry] loaded {arch} from {ckpt}")
    return True

def _ensure_model_loaded(architecture: str) -> None:
    """Load the model on first use. Raises 400 for an unknown name, 503 if it cannot be loaded."""
    arch = architecture.lower()
    entry = MODEL_REGISTRY.get(arch)
    if entry is None:
        raise HTTPException(400, f"Unknown model '{arch}'. Choose from: {', '.join(MODEL_REGISTRY)}")
    if not entry["loaded"]:
        if not _load_arch(arch):
            raise HTTPException(503, f"Model '{arch}' not loaded. {entry['error']}")
        _load_calibration(arch)


def _load_every_model() -> None:
    for arch, entry in MODEL_REGISTRY.items():
        if not entry["loaded"] and _load_arch(arch):
            _load_calibration(arch)


@asynccontextmanager
async def lifespan(app: FastAPI):
    await _init_key_db()
    init_db()
    _webhook_store.init()
    sender = _webhooks.Dispatcher(lambda: redis.Redis.from_url(broker_url(), decode_responses=True))
    sender.start()

    # Check if the checkpoint for the default model exists to satisfy tests
    ckpt = SUPPORTED_ARCHITECTURES.get(DEFAULT_MODEL)
    if ckpt and Path(ckpt).exists():
        app.state.predictor = True
    else:
        app.state.predictor = None

    yield
    sender.stop()

app = FastAPI(
    title="DeepTrace API", version=VERSION, lifespan=lifespan,
    responses={"4XX": {"model": errors.ErrorAnswer, "description": "The request was refused"},
               "5XX": {"model": errors.ErrorAnswer, "description": "The server could not answer"}},
)

from starlette.middleware.base import BaseHTTPMiddleware


class RateLimitHeadersMiddleware(BaseHTTPMiddleware):
    """
    Inject X-RateLimit-* headers into every authenticated response.
    The headers are set by reading the rl_state stored on the request state
    by the require_auth dependency.
    """
    async def dispatch(self, request, call_next):
        response = await call_next(request)
        # Middleware cannot access FastAPI dependency return values directly.
        # We use request.state to pass headers set in the dependency.
        rl = getattr(request.state, "rl_state", None)
        if rl:
            for window, info in rl.items():
                pfx = f"X-RateLimit-{window.capitalize()}"
                response.headers[f"{pfx}-Limit"]   = str(info["limit"])
                response.headers[f"{pfx}-Used"]    = str(info["used"])
                response.headers[f"{pfx}-Reset-In"] = str(info["reset_in"])
        return response

app.add_middleware(RateLimitHeadersMiddleware)

for k, v in [("predictor", None), ("request_count", 0), ("error_count", 0), ("total_latency_ms", 0.0), ("start_time", time.time()), ("limiter", limiter)]:
    setattr(app.state, k, v)

errors.install(app)
app.include_router(_webhook_routes)
app.add_middleware(CORSMiddleware, allow_origins=os.getenv("CORS_ORIGINS", "http://localhost:8000").split(","), allow_methods=["GET", "POST", "DELETE"], allow_headers=["*"],
                   expose_headers=["Retry-After", "X-Processing-Time-Ms", *(f"X-RateLimit-{w}-{k}" for w in ("Minute", "Hour", "Day") for k in ("Limit", "Used", "Reset-In"))])
app.middleware("http")(track_metrics)

ALLOWED_IMAGE_TYPES = {"image/jpeg", "image/png", "image/webp"}

# ── Inference / Prediction Endpoints ──────────────────────────────────────────



from PIL import Image as PILImage


def crop_to_tensor(crop: PILImage.Image, arch: str) -> Any:
    """Shared preprocessing: an aligned crop to a (1, 3, size, size) tensor on DEVICE."""
    from deepfake_recognition.preprocess import to_tensor
    return to_tensor(crop, IMAGE_SIZES[arch]).unsqueeze(0).to(DEVICE)


def decode_image(contents: bytes) -> PILImage.Image:
    from deepfake_recognition.preprocess import load_image
    try:
        return load_image(contents)
    except Exception:
        raise HTTPException(status_code=400, detail="Could not decode image.") from None


NO_FACE_DETAIL = errors.problem(
    "no_face", "No face found. DeepTrace only scores faces, so this file was not scored.",
    "Use a picture where a face is clearly visible, seen from the front and not very small.",
)


def find_faces(image: PILImage.Image, max_faces: int, face_detect: bool = True) -> tuple[list, list]:
    """Detections and aligned crops. Raises 422 if there is no face.

    face_detect=False means the caller says the image already is an aligned crop.
    """
    if not face_detect:
        from deepfake_recognition.utils.face_pipeline import FaceDetection
        return [FaceDetection(0.0, 0.0, float(image.width), float(image.height), 1.0)], [image]
    detections = FACE_PIPELINE.detect(image)[:max_faces]
    if not detections:
        raise HTTPException(status_code=422, detail=NO_FACE_DETAIL)
    return detections, [FACE_PIPELINE.crop(image, d) for d in detections]


def image_to_base64(img: PILImage.Image, fmt: str = "JPEG") -> str:
    """Encode a PIL image as a base64 data-URI string."""
    buf = io.BytesIO()
    img.save(buf, format=fmt, quality=85)
    mime = "image/jpeg" if fmt == "JPEG" else "image/png"
    return f"data:{mime};base64," + base64.b64encode(buf.getvalue()).decode()


def _run_batched_inference(
    net: Any,
    arch: str,
    crops: list,
    detections: list,
    include_explainability: bool = False,
    explain_method: str = "auto",
) -> list:
    """
    Run inference on all face crops in a SINGLE forward pass (batched).
    Dramatically faster than serial inference for 4+ faces.

    Falls back to serial inference for explainability maps (Grad-CAM /
    Attention Rollout require individual inputs).
    """
    import torch

    from deepfake_recognition.labels import p_fake
    from deepfake_recognition.utils.explainability.router import get_explanation
    from deepfake_recognition.utils.model_factory import supports_gradcam
    if not crops:
        return []

    tensors = torch.cat([crop_to_tensor(c, arch) for c in crops], dim=0)

    t0 = time.perf_counter()
    with torch.no_grad():
        logits_batch = net(tensors)                       # (N, 2)
        probs_batch  = _calibrated_softmax(logits_batch, arch) # (N, 2)
    total_ms = (time.perf_counter() - t0) * 1000

    results = []
    for det, crop, fake_prob in zip(detections, crops, p_fake(probs_batch).tolist()):
        real_prob = 1 - fake_prob
        verdict   = "fake" if fake_prob > 0.5 else "real"
        per_face_ms = round(total_ms / len(crops), 2)

        explainability        = None
        explainability_method = "grad_cam" if supports_gradcam(arch) else "attention_rollout"
        explainability_meta   = {}
        if include_explainability:
            # Explainability requires individual tensor — run separately
            try:
                t = crop_to_tensor(crop, arch)
                explainability, explainability_meta = get_explanation(
                    model=net,
                    arch=arch,
                    input_tensor=t,
                    original=crop,
                    method=explain_method,
                    device=DEVICE,
                    shap_explainer_instance=SHAP_EXPLAINER,
                )
                explainability_method = explainability_meta.get("method", explainability_method)
            except Exception as e:
                print(f"[explainability] face#{det.face_idx}: {e}")

        results.append({
            "face_idx":    det.face_idx,
            "bbox":        det.to_dict()["bbox"],
            "keypoints":   det.to_dict()["keypoints"],
            "detection_confidence": det.confidence,
            "prediction":  verdict,
            "outcome":     _outcome(fake_prob, MODEL_REGISTRY[arch]["thresholds"]),
            "p_fake":      round(fake_prob, 4),
            "confidence":  round(max(fake_prob, real_prob), 4),
            "probabilities": {
                "fake": round(fake_prob, 4),
                "real": round(real_prob, 4),
            },
            "explainability":        explainability,
            "explainability_method": explainability_method,
            "explainability_meta":   explainability_meta,
            "inference_time_ms":     per_face_ms,
            "crop_b64":              image_to_base64(crop),
        })

    return results


@app.post("/api/predict/image", tags=["Examine"],
          summary='Examine a photo',
          description='Finds every face in the photo, scores each one with one model and adds a heatmap. The most suspicious face decides the result. Answers 422 if there is no face. Send JPEG, PNG or WebP.',
          response_model=schemas.ImageResult,
          openapi_extra=errors.possible("unsupported_type", "file_too_large", "bad_request", "no_face", "unavailable"))
@limiter.limit("30/minute")
async def predict_image(
    request: Request,
    file:  UploadFile = File(...),
    model: schemas.Architecture = Query(default=DEFAULT_MODEL, description="Which model scores the photo."),
    face_detect: bool = Query(default=True,
        description="Find and align faces first. Set to false only if the image "
                    "already is an aligned DeepTrace face crop."),
    max_faces: int    = Query(default=5, ge=1, le=50,
        description="The most faces to score. The ones found most clearly come first."),
    explain_method: Literal["auto", "grad_cam", "attention_rollout"] = Query(
        default="auto",
        description="How the heatmap is made. auto picks grad_cam for EfficientNet and attention_rollout for the ViT. "
                    "For lime and shap use POST /api/explain.",
    ),
    auth: AuthContext = Depends(require_auth),
):
    # Backward compatibility with test_predict_no_model_503
    if request.app.state.predictor is None:
        raise HTTPException(503, "The model files are missing. Run: git lfs pull")
    t0_total = time.perf_counter()

    if file.content_type not in ALLOWED_IMAGE_TYPES:
        raise HTTPException(415, f"Unsupported type: {file.content_type}")

    contents = await file.read()
    if len(contents) > auth.tier.max_image_mb * 1024 * 1024:
        raise HTTPException(413, f"File too large ({len(contents)//1024}KB). Max {auth.tier.max_image_mb}MB.")

    arch  = model.lower()
    _ensure_model_loaded(arch)
    entry = MODEL_REGISTRY.get(arch)
    if not entry or not entry["loaded"]:
        raise HTTPException(
            status_code=503,
            detail=f"Model '{arch}' not loaded. "
                   f"Check checkpoint at: {SUPPORTED_ARCHITECTURES.get(arch, '?')}"
        )
    net = entry["model"]

    _explain_method = explain_method
    if _explain_method != "auto" and (_explain_method == "attention_rollout") != (arch == "vit_b16"):
        raise HTTPException(400, f"{_explain_method} does not work with {arch}. Use auto.")

    # Read and decode the uploaded image
    pil_image = decode_image(contents)

    detections, crops = find_faces(pil_image, max_faces, face_detect)
    annotated_b64 = image_to_base64(FACE_PIPELINE.draw_boxes(pil_image, detections)) if face_detect else None
    face_results = _run_batched_inference(
        net, arch, crops, detections, include_explainability=True, explain_method=_explain_method,
    )

    # Aggregate verdict: fake if ANY face is fake
    any_fake     = any(r["prediction"] == "fake" for r in face_results)
    agg_verdict  = "fake" if any_fake else "real"
    agg_conf     = max(r["confidence"] for r in face_results)
    fake_faces   = [r["face_idx"] for r in face_results
                    if r["prediction"] == "fake"]

    elapsed_ms = round((time.perf_counter() - t0_total) * 1000, 1)

    # Calibration metadata
    cal = CALIBRATION_REGISTRY.get(arch)
    cal_meta = {
        "calibrated": cal is not None,
        "temperature": round(cal.temperature, 4) if cal else 1.0,
        "ece_improvement": cal.ece_improvement if cal and cal.ece_improvement is not None else None,
    }

    return {
        # Top-level aggregate — backward compatible
        "label":       agg_verdict,
        "prediction":  agg_verdict,
        # The most suspicious face decides, as for "prediction"
        "outcome":     _outcome(max(r["p_fake"] for r in face_results), entry["thresholds"]),
        "p_fake":      max(r["p_fake"] for r in face_results),
        "model":       _model_info(arch),
        "confidence":  agg_conf,
        "architecture": arch,
        "processing_ms": elapsed_ms,
        "inference_time_ms": elapsed_ms,

        # Face-level detail
        "mode":            "face_detect" if face_detect else "pre_cropped",
        "faces_detected":  len(detections),
        "faces_analysed":  len(face_results),
        "fake_face_indices": fake_faces,
        "face_results":    face_results,
        "annotated_image": annotated_b64,

        # Calibration
        "calibration":           cal_meta,

        # Backward-compat: first face explainability at top level
        "gradcam_image":         face_results[0]["explainability"],
        "explainability":        face_results[0]["explainability"],
        "explainability_method": face_results[0]["explainability_method"],
        "explainability_meta":   face_results[0].get("explainability_meta", {}),
        "probabilities":         face_results[0]["probabilities"],
        "_auth": {
            "key_id": auth.key_id,
            "tier":   auth.tier.name,
        },
    }


@app.post("/api/predict/ensemble", tags=["Examine"],
          summary='Examine a photo with all models',
          description='Averages the calibrated scores of every model. On validation this was not clearly better than the ViT alone. Needs a pro or admin key.',
          response_model=schemas.EnsembleResult,
          openapi_extra=errors.possible("file_too_large", "bad_request", "no_face", "unavailable"))
async def predict_ensemble(
    file:      UploadFile = File(...),
    threshold: float = Query(default=0.5, ge=0, le=1,
        description="Scores from this value up count as fake."),
    max_faces: int = Query(default=5, ge=1, le=50, description="The most faces to score. The ones found most clearly come first."),
    auth: AuthContext = Depends(require_feature("can_use_ensemble")),
):
    # Decode image
    contents = await file.read()
    if len(contents) > auth.tier.max_image_mb * 1024 * 1024:
        raise HTTPException(413, f"File too large. Max {auth.tier.max_image_mb}MB.")
    pil_image = decode_image(contents)

    detections, crops = find_faces(pil_image, max_faces)
    _load_every_model()
    per_face_probs = [_collect_member_probs(crop) for crop in crops]
    if not per_face_probs[0]:
        raise HTTPException(503, "No model could be loaded. Run: git lfs pull")

    # Every face gets its own result. The top-level verdict is the most suspicious face.
    face_scores = [ENSEMBLE.score(probs) for probs in per_face_probs]
    top = max(range(len(crops)), key=lambda i: face_scores[i]["ensemble_fake_prob"])
    member_probs, result = per_face_probs[top], face_scores[top]

    # Apply custom threshold
    ensemble_p  = result["ensemble_fake_prob"]
    verdict     = "fake" if ensemble_p >= threshold else "real"
    confidence  = max(ensemble_p, 1 - ensemble_p)

    # Per-model detail (for transparency)
    per_model = {}
    for arch, fake_p in member_probs.items():
        entry = MODEL_REGISTRY.get(arch, {})
        per_model[arch] = {
            "fake_prob":   fake_p,
            "real_prob":   round(1 - fake_p, 4),
            "verdict":     "fake" if fake_p >= threshold else "real",
            "temperature": round(CALIBRATION_REGISTRY[arch].temperature, 4) if CALIBRATION_REGISTRY.get(arch) else 1.0,
            "calibrated":  CALIBRATION_REGISTRY.get(arch) is not None,
            "params":      entry.get("params", 0),
        }

    return {
        # Top-level verdict — backward compatible
        "prediction":  verdict,
        "confidence":  round(float(confidence), 4),
        "mode":        "ensemble",

        # Faces
        "faces_detected": len(detections),
        "top_face_idx":   detections[top].face_idx,
        "face_results": [
            {
                "face_idx":   det.face_idx,
                "bbox":       det.to_dict()["bbox"],
                "prediction": "fake" if score["ensemble_fake_prob"] >= threshold else "real",
                "fake_prob":  score["ensemble_fake_prob"],
                "per_model":  probs,
            }
            for det, score, probs in zip(detections, face_scores, per_face_probs)
        ],

        # Ensemble detail
        "ensemble": {
            **result,
            "threshold": threshold,
            "verdict":   verdict,           # re-apply threshold
            "confidence": round(float(confidence), 4),
        },

        # Per-model breakdown
        "per_model": per_model,

        # Metadata
        "n_models_loaded": len(member_probs),
        "calibration_applied": all(
            CALIBRATION_REGISTRY.get(a) is not None
            for a in member_probs
        ),
        "_auth": {
            "key_id": auth.key_id,
            "tier":   auth.tier.name,
        },
    }


@app.post("/api/predict/group", tags=["Examine"],
          summary='Examine a group photo',
          description='Scores every face in a photo and combines them by the strategy you choose. Use this for pictures with many people.',
          response_model=schemas.GroupResult,
          openapi_extra=errors.possible("file_too_large", "bad_request", "no_face", "unavailable"))
async def predict_group(
    file: UploadFile = File(...),

    model: schemas.Architecture = Query(default=DEFAULT_MODEL, description="Which model scores the faces."),

    # Face detection params
    min_confidence: float = Query(
        default=0.5, ge=0.1, le=1,
        description="How sure the face finder must be.",
    ),
    min_face_fraction: float = Query(
        default=0.0, ge=0, le=1,
        description="Minimum face area as a fraction of image area. "
                    "Smaller faces are ignored. Faces under 40 px are always ignored.",
    ),
    iou_threshold: float = Query(
        default=0.45, ge=0, le=1,
        description="Two boxes that overlap more than this count as the same face.",
    ),
    max_faces: int = Query(
        default=20, ge=1, le=50,
        description="The most faces to score. The ones found most clearly come first.",
    ),

    # Verdict aggregation
    strategy: Literal["any_fake", "majority", "weighted", "confident"] = Query(
        default="any_fake",
        description="How the faces decide the verdict. any_fake: one fake is enough. majority: more than half. "
                    "weighted: larger faces count more. confident: one score above confidence_threshold.",
    ),
    confidence_threshold: float = Query(
        default=0.70, ge=0, le=1,
        description="Only for the confident strategy.",
    ),

    # Response size controls
    include_crops: bool = Query(
        default=True,
        description="Add every face crop to the answer.",
    ),
    include_explainability: bool = Query(
        default=False,
        description="Add a heatmap for every face. This makes the answer much larger.",
    ),
    auth: AuthContext = Depends(require_auth),
):
    from deepfake_recognition.utils.face_pipeline import FacePipeline
    from deepfake_recognition.utils.multi_face import build_group_response

    # ── Model lookup ────────────────────────────────────────────────────────
    arch  = model.lower()
    _ensure_model_loaded(arch)
    entry = MODEL_REGISTRY.get(arch)
    if not entry or not entry["loaded"]:
        raise HTTPException(
            status_code=503,
            detail=f"Model '{arch}' not loaded. "
                   f"Check checkpoint: {SUPPORTED_ARCHITECTURES.get(arch, '?')}"
        )
    net = entry["model"]

    # ── Image decode ────────────────────────────────────────────────────────
    contents = await file.read()
    if len(contents) > auth.tier.max_image_mb * 1024 * 1024:
        raise HTTPException(413, f"File too large. Max {auth.tier.max_image_mb}MB.")
    pil_image = decode_image(contents)

    img_w, img_h = pil_image.size

    # ── Face detection with per-request params ───────────────────────────────
    pipeline = FacePipeline(
        min_detection_confidence=min_confidence,
        max_faces=max_faces,
        iou_threshold=iou_threshold,
        min_face_fraction=min_face_fraction,
    )

    try:
        detections, crops = pipeline.process(pil_image)
    finally:
        pipeline.close()

    if not detections:
        raise HTTPException(status_code=422, detail=NO_FACE_DETAIL)

    # ── Batched inference ───────────────────────────────────────────────────
    face_results = _run_batched_inference(
        net, arch, crops, detections,
        include_explainability=include_explainability,
    )

    # ── Annotated image with verdict-coloured boxes ─────────────────────────
    verdicts_map = {r["face_idx"]: r["prediction"] for r in face_results}
    annotated    = FacePipeline.draw_boxes(pil_image, detections, verdicts=verdicts_map)
    annotated_b64 = image_to_base64(annotated)

    # ── Build response ──────────────────────────────────────────────────────
    res = build_group_response(
        face_results=face_results,
        detections=detections,
        annotated_b64=annotated_b64,
        arch=arch,
        image_width=img_w,
        image_height=img_h,
        strategy=strategy,
        confidence_threshold=confidence_threshold,
        include_crops=include_crops,
        include_explainability=include_explainability,
    )
    res["_auth"] = {
        "key_id": auth.key_id,
        "tier":   auth.tier.name,
    }
    return res


@app.post("/api/predict/video/sync", tags=["Examine"],
          summary='Examine a short video now',
          description='Examines up to 32 frames and answers when it is done. For longer videos use POST /api/predict/video.',
          response_model=schemas.VideoNow,
          openapi_extra=errors.possible("unsupported_type", "file_too_large", "no_face", "unavailable"))
@limiter.limit("5/minute")
async def predict_video_sync(
    request: Request,
    file: UploadFile = File(...),
    model: schemas.Architecture = Query(default=DEFAULT_MODEL, description="Which model scores the frames."),
    sample_frames: int = Query(default=16, ge=1, le=32, description="How many frames to examine, spread over the video."),
    auth: AuthContext = Depends(require_auth),
):
    if request.app.state.predictor is None:
        raise HTTPException(503, "No model loaded.")

    arch = model.lower()
    _ensure_model_loaded(arch)
    entry = MODEL_REGISTRY.get(arch)
    if not entry or not entry["loaded"]:
        raise HTTPException(
            status_code=503,
            detail=f"Model '{arch}' not loaded. Check checkpoint at {SUPPORTED_ARCHITECTURES.get(arch, '?')}"
        )

    net = entry["model"]

    data = await file.read()
    if len(data) > auth.tier.max_video_mb * 1024 * 1024:
        raise HTTPException(413, f"Video too large. Max {auth.tier.max_video_mb}MB.")

    import tempfile

    import cv2
    from PIL import Image

    with tempfile.NamedTemporaryFile(suffix=".mp4", delete=False) as tmp:
        tmp.write(data)
        tmp_path = tmp.name

    try:
        t0 = time.time()
        cap = cv2.VideoCapture(tmp_path)
        if not cap.isOpened():
            raise HTTPException(415, "The file could not be read as a video.")
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 1
        preds = []

        import torch

        from deepfake_recognition.audio.audio_fusion import fuse_verdicts
        from deepfake_recognition.labels import p_fake

        all_logits = []
        n_frames = min(sample_frames, 32)
        for i in range(n_frames):
            frame_idx = int(i * total / n_frames)
            cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
            ret, frame = cap.read()
            if not ret:
                continue
            img = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            faces = FACE_PIPELINE.detect(img)
            if not faces:
                continue
            crop = FACE_PIPELINE.crop(img, max(faces, key=lambda f: f.area))
            with torch.no_grad():
                logits = net(crop_to_tensor(crop, arch))
            all_logits.append(logits)
            prob_fake = float(p_fake(_calibrated_softmax(logits, arch))[0])
            preds.append({
                "frame_idx": frame_idx,
                "label": "fake" if prob_fake > 0.5 else "real",
                "prob_fake": round(prob_fake, 4)
            })

        cap.release()

        if not preds:
            raise HTTPException(status_code=422, detail=NO_FACE_DETAIL)

        # Same rule as evaluation: average the frame logits, then convert to a probability.
        mean_logits = torch.cat(all_logits).mean(dim=0, keepdim=True)
        avg_fake = float(p_fake(_calibrated_softmax(mean_logits, arch))[0])
        avg_label = "fake" if avg_fake > 0.5 else "real"

        # ── Audio analysis ─────────────────────────────────────────────────
        audio_result: AudioResult | None = None
        if AUDIO_PIPELINE.loaded:
            try:
                audio_result = AUDIO_PIPELINE.analyse_file(tmp_path)
            except Exception as e:
                print(f"[audio] analysis failed: {e}")

        # ── Fusion ──────────────────────────────────────────────────────────
        audio_spoof_prob = audio_result.spoof_prob if (
            audio_result and audio_result.has_audio and not audio_result.error
        ) else None

        fusion = fuse_verdicts(
            visual_fake_prob = avg_fake,
            audio_spoof_prob = audio_spoof_prob,
            strategy         = "weighted",
        )

        fake_frames = sum(1 for p in preds if p["label"] == "fake")
        real_frames = sum(1 for p in preds if p["label"] == "real")

        # ── Response ─────────────────────────────────────────────────────────
        return {
            # Top-level fused verdict — backward compatible field names
            "prediction":   fusion["verdict"],
            "label":        fusion["verdict"],
            "confidence":   fusion["confidence"],
            "architecture": arch,
            "mode":         "video_multimodal",
            "processing_ms": round((time.time() - t0) * 1000, 1),
            "frame_predictions": preds,

            # Visual sub-result (existing fields, now nested)
            "visual_result": {
                "prediction":       avg_label,
                "fake_prob":        round(avg_fake, 4),
                "real_prob":        round(1 - avg_fake, 4),
                "frames_analysed":  len(preds),
                "fake_frames":      fake_frames,
                "real_frames":      real_frames,
            },

            # Audio sub-result
            "audio_result": audio_result.to_dict() if audio_result else {
                "has_audio": None,
                "error": "Not analysed: no audio checkpoint is installed.",
            },

            # Fusion metadata
            "fusion": fusion,
            "_auth": {
                "key_id": auth.key_id,
                "tier":   auth.tier.name,
            },
        }
    finally:
        try:
            os.unlink(tmp_path)
        except Exception:
            pass

# ── Async Video Job Endpoints ─────────────────────────────────────────────────

VIDEO_EXTENSIONS = {".mp4", ".avi", ".mov", ".mkv", ".webm", ".flv", ".m4v"}
VIDEO_MAX_SIZE_MB = int(os.environ.get("DEEPTRACE_VIDEO_MAX_MB", "2000"))
JOB_NOT_FOUND = errors.problem("job_not_found", "This key has no job with that id, or the job is too old.",
                               "Check the id. Results are deleted after a while.")
NO_QUEUE = errors.problem("queue_unavailable", "Video jobs are not available, because the server cannot reach Redis.",
                          "Start Redis and the worker, or send short videos to /api/predict/video/sync.")


def _refuse_too_many_jobs(auth: AuthContext) -> None:
    active = EXPLAIN_CACHE.active_count(auth.key_id)
    with suppress(redis.RedisError):
        active += _job_store.count_active(auth.key_id)
    if active >= auth.tier.max_concurrent_jobs:
        raise HTTPException(429, errors.problem(
            "too_many_jobs", f"This key already has {active} unfinished job(s). Its limit is {auth.tier.max_concurrent_jobs}.",
            "Wait until a job has ended, or cancel one."))


@app.post("/api/predict/video", tags=["Examine"],
          summary='Submit a video job',
          description='Stores the video and returns a job id at once. A worker examines one frame every few seconds. Ask GET /api/jobs/{job_id} for the result, or create a webhook. Needs Redis and a worker.',
          response_model=schemas.VideoAccepted,
          openapi_extra=errors.possible("unsupported_type", "file_too_large", "bad_request", "too_many_jobs", "queue_unavailable"))
async def predict_video_async(
    file:               UploadFile = File(...),
    model:              schemas.Architecture = Query(default=DEFAULT_MODEL, description="Which model scores the frames."),
    sample_every_n_sec: float      = Query(default=5.0, gt=0, le=600,
        description="Examine one frame every so many seconds."),
    max_frames:         int        = Query(default=120, ge=1, le=1000,
        description="The most frames to examine."),
    fusion_strategy:    Literal["weighted", "conflict_flag", "visual_only"] = Query(default="weighted",
        description="How picture and sound are combined. It only matters if you install an audio checkpoint."),
    run_ensemble:       bool       = Query(default=False,
        description="Average all models instead of using one. Slower, and on validation not clearly better than the ViT alone."),
    auth: AuthContext = Depends(require_auth),
):
    # Validate extension
    ext = Path(file.filename or "upload.mp4").suffix.lower()
    if ext not in VIDEO_EXTENSIONS:
        raise HTTPException(
            status_code=415,
            detail=f"Unsupported video format: '{ext}'. "
                   f"Supported: {sorted(VIDEO_EXTENSIONS)}",
        )

    arch = model

    _refuse_too_many_jobs(auth)
    limit = min(auth.tier.max_video_mb, VIDEO_MAX_SIZE_MB) * 1024 * 1024
    safe_name = f"{uuid.uuid4()}{ext}"
    video_path = VIDEO_UPLOAD_DIR / safe_name
    file_size = 0
    try:
        with open(video_path, "wb") as target:
            while chunk := await file.read(1024 * 1024):
                file_size += len(chunk)
                if file_size > limit:
                    raise HTTPException(413, f"File too large. The limit for this key is {limit // (1024 * 1024)} MB.")
                target.write(chunk)
    except OSError as error:
        video_path.unlink(missing_ok=True)
        raise HTTPException(500, "The video could not be saved.") from error
    except HTTPException:
        video_path.unlink(missing_ok=True)
        raise
    if file_size == 0:
        video_path.unlink(missing_ok=True)
        raise HTTPException(400, "The file is empty.")

    options = {"sample_every_n_sec": sample_every_n_sec, "max_frames": max_frames,
               "fusion_strategy": fusion_strategy, "run_ensemble": run_ensemble}
    try:
        job_id = _job_store.create_job(
            filename=file.filename or safe_name, model=arch, file_size=file_size,
            options={**options, "submitted_by": auth.key_id, "video_path": str(video_path)})
        task = _celery_app.send_task("worker.tasks.analyse_video", queue="video", retry=False,
                                     kwargs={"job_id": job_id, "video_path": str(video_path), "model": arch, **options})
        _job_store.set_celery_id(job_id, task.id)
    except (redis.RedisError, OperationalError) as error:
        video_path.unlink(missing_ok=True)
        raise HTTPException(503, NO_QUEUE) from error

    return {
        "job_id":      job_id,
        "celery_id":   task.id,
        "status":      "pending",
        "filename":    file.filename,
        "file_size":   file_size,
        "model":       arch,
        "poll_url":    f"/api/jobs/{job_id}",
        "cancel_url":  f"/api/jobs/{job_id}/cancel",
        "submitted_at": time.time(),
        "options": options,
        "_auth": {
            "key_id": auth.key_id,
            "tier":   auth.tier.name,
        },
    }


def _own_job(job_id: str, auth: AuthContext) -> dict:
    try:
        job = _job_store.get_job(job_id)
    except redis.RedisError as error:
        raise HTTPException(503, NO_QUEUE) from error
    if job is None or (job.pop("submitted_by") != auth.key_id and not auth.tier.can_manage_keys):
        raise HTTPException(404, JOB_NOT_FOUND)
    return job


@app.get("/api/jobs/{job_id}", tags=["Video jobs"], summary="Get a video job",
         description="Status, progress and result of a video job that your key submitted. Admins can read every job.",
         response_model=schemas.Job,
          openapi_extra=errors.possible("job_not_found", "queue_unavailable"))
def get_job_status(job_id: str, auth: AuthContext = Depends(require_auth)):
    return _own_job(job_id, auth)


@app.get("/api/jobs", tags=["Video jobs"], summary="List video jobs",
         description="The latest video jobs that your key submitted, newest first. Admins see the jobs of every key.",
         response_model=schemas.JobList,
          openapi_extra=errors.possible("queue_unavailable"))
def list_jobs(limit: int = Query(default=20, ge=1, le=100, description="How many jobs to return."),
              auth: AuthContext = Depends(require_auth)):
    try:
        return {"jobs": _job_store.list_jobs(limit=limit, submitted_by=None if auth.tier.can_manage_keys else auth.key_id)}
    except redis.RedisError as error:
        raise HTTPException(503, NO_QUEUE) from error


@app.post("/api/jobs/{job_id}/cancel", tags=["Video jobs"], summary="Cancel a video job",
          description="Stops a job that is waiting or running. The worker stops at the next step and deletes the video. "
                      "A job that has already ended keeps its status.",
          response_model=schemas.Cancelled,
          openapi_extra=errors.possible("job_not_found", "queue_unavailable"))
def cancel_job(job_id: str, auth: AuthContext = Depends(require_auth)):
    job = _own_job(job_id, auth)
    if not _job_store.set_cancelled(job_id):
        return {"job_id": job_id, "status": _own_job(job_id, auth)["status"], "message": "The job had already ended."}
    if job["celery_id"]:
        with suppress(OperationalError, redis.RedisError):
            AsyncResult(job["celery_id"], app=_celery_app).revoke()
    if job["status"] == "pending" and job["video_path"]:
        with suppress(OSError):
            os.unlink(job["video_path"])
    return {"job_id": job_id, "status": "cancelled"}


# ── Model Registry & Compare Endpoints ───────────────────────────────────────

@app.get("/api/models", tags=["Models"],
          summary='List models',
          description='Every model with its state, file, fingerprint and calibration. Models are loaded when they are first used.',
          response_model=dict[str, schemas.ModelState])
async def list_models(auth: AuthContext = Depends(require_auth)):
    from deepfake_recognition.utils.model_factory import supports_gradcam
    result = {}
    for arch, entry in MODEL_REGISTRY.items():
        cal = CALIBRATION_REGISTRY.get(arch)
        result[arch] = {
            "loaded":     entry["loaded"],
            "error":      entry["error"],
            "sha256":     entry["sha256"],
            "thresholds": entry["thresholds"],
            "checkpoint": entry["checkpoint"],
            "params":     entry["params"],
            "explainability_method": "grad_cam" if supports_gradcam(arch) else "attention_rollout",
            "calibrated": cal is not None,
            "temperature": round(cal.temperature, 4) if cal else None,
        }
    return result


def _load_or_refuse(arch: str, checkpoint: str | None = None) -> dict:
    if not _load_arch(arch, checkpoint):
        raise HTTPException(503, f"Model '{arch}' not loaded. {MODEL_REGISTRY[arch]['error']}")
    _load_calibration(arch)
    return {"architecture": arch, "checkpoint": MODEL_REGISTRY[arch]["checkpoint"], "params": MODEL_REGISTRY[arch]["params"]}


@app.post("/api/model/load", tags=["Models"], summary="Load a model",
          description="Loads a model into memory before its first use, so that the first photo is not slower. Admin keys only.",
          response_model=schemas.ModelLoaded,
          openapi_extra=errors.possible("unavailable"))
def load_model(body: schemas.ModelRequest, auth: AuthContext = Depends(require_admin)):
    return {"status": "loaded", **_load_or_refuse(body.architecture)}


@app.post("/api/model/reload", tags=["Models"], summary="Reload a model",
          description="Reads a model file and its calibration again, for example after training. Admin keys only.",
          response_model=schemas.ModelLoaded,
          openapi_extra=errors.possible("unavailable"))
def reload_model(body: schemas.ReloadRequest, auth: AuthContext = Depends(require_admin)):
    result = _load_or_refuse(body.architecture, body.checkpoint_path)
    if body.architecture == DEFAULT_MODEL:
        app.state.predictor = True
    return {"status": "reloaded", **result}


@app.post("/api/model/calibrate", tags=["Models"], summary="Reload calibration",
          description="Reads the temperature files again, for one model or for all. Admin keys only.",
          response_model=schemas.CalibrationReloaded)
def reload_calibration(body: schemas.CalibrationRequest, auth: AuthContext = Depends(require_admin)):
    chosen = list(SUPPORTED_ARCHITECTURES) if body.architecture == "all" else [body.architecture]
    for arch in chosen:
        _load_calibration(arch)
    return {"status": "reloaded", "architectures": {arch: {
        "calibrated": CALIBRATION_REGISTRY[arch] is not None,
        "temperature": round(CALIBRATION_REGISTRY[arch].temperature, 4) if CALIBRATION_REGISTRY[arch] else None,
    } for arch in chosen}}


@app.post("/api/compare", tags=["Examine"],
          summary='Compare all models on a photo',
          description='Examines one photo with every model and shows the scores side by side.',
          response_model=schemas.Comparison,
          openapi_extra=errors.possible("unsupported_type", "file_too_large", "bad_request", "no_face"))
async def compare_models(
    file: UploadFile = File(...),
    face_detect: bool = Query(default=True, description="Find and align faces first."),
    max_faces: int    = Query(default=3, ge=1, le=50, description="The most faces to score. The ones found most clearly come first."),
    auth: AuthContext = Depends(require_auth),
):
    if file.content_type not in ALLOWED_IMAGE_TYPES:
        raise HTTPException(415, f"Unsupported type: {file.content_type}")

    contents = await file.read()
    if len(contents) > auth.tier.max_image_mb * 1024 * 1024:
        raise HTTPException(413, f"File too large. Max {auth.tier.max_image_mb}MB.")

    # Read and decode the uploaded image
    pil_image = decode_image(contents)

    from deepfake_recognition.utils.model_factory import supports_gradcam

    # Detect once — share crops across all models
    detections, crops = find_faces(pil_image, max_faces, face_detect)

    _load_every_model()
    results = {}
    for arch, entry in MODEL_REGISTRY.items():
        if not entry["loaded"]:
            results[arch] = {"error": entry["error"] or "not loaded"}
            continue

        net = entry["model"]

        model_faces = _run_batched_inference(net, arch, crops, detections)

        # Aggregate per-model
        any_fake  = any(r["prediction"] == "fake" for r in model_faces)
        agg_conf  = max(r["confidence"] for r in model_faces) if model_faces else 0.0
        # Calculate P(fake) and P(real) for model aggregation
        fake_prob = sum(r["probabilities"]["fake"] for r in model_faces) / len(model_faces) if model_faces else 0.5
        results[arch] = {
            "prediction":           "fake" if any_fake else "real",
            "confidence":           agg_conf,
            "probabilities": {
                "fake": round(fake_prob, 4),
                "real": round(1 - fake_prob, 4),
            },
            "face_results":         model_faces,
            "params":               entry["params"],
            "explainability_method": ("grad_cam" if supports_gradcam(arch)
                                       else "attention_rollout"),
        }

    # Consensus
    verdicts = [v["prediction"] for v in results.values() if "prediction" in v]
    consensus = max(set(verdicts), key=verdicts.count) if verdicts else "unknown"

    # Annotated image (shared across models)
    annotated_b64 = None
    if face_detect:
        annotated = FACE_PIPELINE.draw_boxes(pil_image, detections)
        annotated_b64 = image_to_base64(annotated)

    # ── Ensemble verdict ─────────────────────────────────────────────────────
    # Collect calibrated fake probs from compare results
    member_probs_compare = {
        arch: r["probabilities"]["fake"]
        for arch, r in results.items()
        if "probabilities" in r and "fake" in r.get("probabilities", {})
    }
    ensemble_result = None
    if member_probs_compare:
        ensemble_result = ENSEMBLE.score(member_probs_compare)

    # Return
    return {
        "models":          results,
        "consensus":       consensus,
        "agreement":       len(set(verdicts)) == 1 if verdicts else False,
        "faces_detected":  len(detections),
        "mode":            "face_detect" if face_detect else "pre_cropped",
        "annotated_image": annotated_b64,
        "ensemble":        ensemble_result,
        "_auth": {
            "key_id": auth.key_id,
            "tier":   auth.tier.name,
        },
    }

AUDIO_MIME_TYPES = {
    ".mp3", ".wav", ".flac", ".m4a", ".ogg",
    ".aac", ".wma", ".opus",
}

@app.post("/api/predict/audio", tags=["Examine"],
          summary='Examine a voice recording',
          description='Needs your own checkpoint: this project has no trained audio model, so the endpoint answers 503 until you install one.',
          response_model=schemas.AudioAnswer,
          openapi_extra=errors.possible("unsupported_type", "audio_unavailable"))
async def predict_audio(
    file: UploadFile = File(...),
    aggregate: Literal["mean", "majority", "max_spoof"] = Query(
        default="mean",
        description="How the segments are combined.",
    ),
    auth: AuthContext = Depends(require_auth),
):
    if not AUDIO_PIPELINE.loaded:
        print("[audio] Lazily loading audio pipeline on request...", flush=True)
        AUDIO_PIPELINE.load()
    if not AUDIO_PIPELINE.loaded:
        raise HTTPException(
            status_code=503,
            detail=errors.problem("audio_unavailable", "Audio analysis is not available: this project has no trained audio model yet.",
                                  "Install your own AASIST checkpoint on the server as checkpoints/aasist/best.pth."),
        )

    ext = Path(file.filename or "upload.wav").suffix.lower()
    if ext not in AUDIO_MIME_TYPES:
        raise HTTPException(
            status_code=415,
            detail=f"Unsupported audio format: '{ext}'. "
                   f"Supported: {sorted(AUDIO_MIME_TYPES)}",
        )

    contents = await file.read()

    # Temporarily override aggregate mode if requested
    original_aggregate       = AUDIO_PIPELINE.aggregate
    AUDIO_PIPELINE.aggregate = aggregate
    try:
        result = AUDIO_PIPELINE.analyse_bytes(contents, filename=file.filename or "upload.wav")
    finally:
        AUDIO_PIPELINE.aggregate = original_aggregate

    if result.error:
        raise HTTPException(status_code=422, detail=result.error)

    return {
        "prediction":    result.prediction,    # "spoof" | "bonafide"
        "confidence":    result.confidence,
        "mode":          "audio_only",
        "audio_result":  result.to_dict(),
        "_auth": {
            "key_id": auth.key_id,
            "tier":   auth.tier.name,
        },
    }


# ── Async Explainability Endpoints ────────────────────────────────────────────

@app.post("/api/explain", tags=["Explain"],
          summary='Ask for an explanation',
          description='Starts a slow explanation, LIME or SHAP, of the largest face. It returns a job id at once. Needs a pro or admin key.',
          response_model=schemas.ExplainAccepted,
          openapi_extra=errors.possible("file_too_large", "bad_request", "no_face", "too_many_jobs", "unavailable"))
async def submit_explain_job(
    file:           UploadFile = File(...),
    model: schemas.Architecture = Query(default=DEFAULT_MODEL, description="Which model to explain."),
    method: Literal["lime", "shap"] = Query(default="lime", description="lime hides parts of the face and watches the score. shap estimates what every part adds to it."),
    lime_samples: int = Query(default=1000, ge=50, le=5000, description="Only for lime: how many variations to score."),
    lime_segments: int = Query(default=75, ge=5, le=300, description="Only for lime: into how many parts the face is cut."),
    lime_top_k: int = Query(default=10, ge=1, le=100, description="Only for lime: how many parts to highlight."),
    lime_pos_only: bool = Query(default=False, description="Only for lime: show only parts that speak for fake."),
    shap_n_bg: int = Query(default=50, ge=1, le=200, description="Only for shap: how many background pictures to compare with."),
    shap_n_evals: int = Query(default=50, ge=10, le=1000, description="Only for shap: how many variations to score."),
    auth: AuthContext = Depends(require_feature("can_use_explain")),
):
    from deepfake_recognition.utils.explainability.router import get_explanation
    _refuse_too_many_jobs(auth)

    arch  = model.lower()
    _ensure_model_loaded(arch)
    entry = MODEL_REGISTRY.get(arch)
    if not entry or not entry["loaded"]:
        raise HTTPException(status_code=503,
                            detail=f"Model '{arch}' not loaded.")

    contents = await file.read()
    if len(contents) > auth.tier.max_image_mb * 1024 * 1024:
        raise HTTPException(413, f"File too large. Max {auth.tier.max_image_mb}MB.")
    pil_image = decode_image(contents)

    net   = entry["model"]
    dev   = DEVICE

    # Explain the largest face, on the same crop that is scored
    detections, crops = find_faces(pil_image, max_faces=20)
    pil_image = crops[max(range(len(crops)), key=lambda i: detections[i].area)]
    tensor = crop_to_tensor(pil_image, arch)

    # Capture everything the job needs — avoid closure over request objects
    _arch       = arch
    _pil        = pil_image.copy()
    _net        = net
    _method     = method
    _lime_kw    = dict(
        lime_num_samples=lime_samples,
        lime_num_superpixels=lime_segments,
        lime_top_k=lime_top_k,
        lime_positive_only=lime_pos_only,
    )
    _shap_kw    = dict(
        shap_n_background=shap_n_bg,
        shap_n_evals=shap_n_evals,
        shap_explainer_instance=SHAP_EXPLAINER,
    )

    def _job():
        kw = _lime_kw if _method == "lime" else _shap_kw
        b64, meta = get_explanation(
            model=_net, arch=_arch,
            input_tensor=tensor, original=_pil,
            method=_method, device=dev, **kw,
        )
        return {"explainability": b64, "explainability_meta": meta}

    def _notify(job_id: str, job: dict) -> None:
        _webhooks.emit(events.job_event(job_id, "explanation", job["status"], auth.key_id, error=job["error"]))

    job_id = EXPLAIN_CACHE.submit(_job, owner=auth.key_id, on_finish=_notify)

    return {
        "job_id":    job_id,
        "status":    "pending",
        "method":    method,
        "model":     arch,
        "poll_url":  f"/api/explain/{job_id}",
        "cancel_url": f"/api/explain/{job_id}/cancel",
        "estimated_seconds": 8 if method == "lime" else 18,
        "_auth": {
            "key_id": auth.key_id,
            "tier":   auth.tier.name,
        },
    }


def _own_explanation(job_id: str, auth: AuthContext) -> dict:
    job = EXPLAIN_CACHE.get(job_id)
    if job is None or (job.pop("owner") != auth.key_id and not auth.tier.can_manage_keys):
        raise HTTPException(404, JOB_NOT_FOUND)
    return job


@app.get("/api/explain/{job_id}", tags=["Explain"], summary="Get an explanation",
         description="Status and result of an explanation that your key asked for. Results are kept for 5 minutes.",
         response_model=schemas.ExplainJob,
          openapi_extra=errors.possible("job_not_found"))
def poll_explain_job(job_id: str, auth: AuthContext = Depends(require_auth)):
    return _own_explanation(job_id, auth)


@app.post("/api/explain/{job_id}/cancel", tags=["Explain"], summary="Cancel an explanation",
          description="Cancels an explanation that is waiting or running. The result of a running one is thrown away.",
          response_model=schemas.Cancelled,
          openapi_extra=errors.possible("job_not_found"))
def cancel_explain_job(job_id: str, auth: AuthContext = Depends(require_auth)):
    _own_explanation(job_id, auth)
    if EXPLAIN_CACHE.cancel(job_id):
        return {"job_id": job_id, "status": "cancelled"}
    return {"job_id": job_id, "status": _own_explanation(job_id, auth)["status"], "message": "The job had already ended."}


@app.post("/api/ensemble/reload", tags=["Models"],
          summary='Reload the ensemble weights',
          description='Reads checkpoints/ensemble/weights.json again. The file only exists if you fitted an ensemble yourself. Admin keys only.',
          response_model=schemas.EnsembleReloaded,
          openapi_extra=errors.possible("not_found"))
async def reload_ensemble(auth: AuthContext = Depends(require_admin)):
    global ENSEMBLE
    path = "checkpoints/ensemble/weights.json"
    if not Path(path).exists():
        raise HTTPException(
            status_code=404,
            detail=f"weights.json not found at {path}. "
                   "Run: python training/fit_ensemble.py"
        )
    from deepfake_recognition.utils.ensemble import EnsembleScorer
    try:
        ENSEMBLE = EnsembleScorer(weights_path=path)
        return {
            "status":   "reloaded",
            "strategy": ENSEMBLE.strategy,
            "weights":  ENSEMBLE.active_weights
                        if ENSEMBLE.strategy == "weighted_average" else None,
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail="The ensemble weights could not be loaded.") from e


# ── System / Health / Config Endpoints ────────────────────────────────────────

@app.get("/api/health", tags=["System"],
          summary='Check the server',
          description='Whether the server, the model, Redis and webhooks are ready. Needs no key.',
          response_model=schemas.Health)
def health(model: schemas.Architecture = Query(default=DEFAULT_MODEL, description="Which model to report on.")):
    arch = model.lower()
    entry = MODEL_REGISTRY.get(arch)
    loaded = entry is not None and entry["loaded"]

    try:
        client = redis.Redis.from_url(broker_url(), socket_connect_timeout=2, socket_timeout=2)
        redis_connected, video_queue_len = True, client.llen("video")
    except redis.RedisError:
        redis_connected, video_queue_len = False, -1
    try:
        _webhook_store.cipher()
        webhooks_enabled = True
    except _webhook_store.NotConfigured:
        webhooks_enabled = False

    return {
        "status": "ok",
        "model_loaded": loaded,
        "audio_model_loaded": AUDIO_PIPELINE.loaded,
        "explain_queue_pending": EXPLAIN_CACHE.pending_count(),
        "ensemble_strategy":  ENSEMBLE.strategy,
        "webhooks_enabled":   webhooks_enabled,
        "ensemble_members":   list(ENSEMBLE.active_weights.keys())
                              if ENSEMBLE.strategy == "weighted_average" else [],
        "redis_connected":    redis_connected,
        "video_queue_depth":  video_queue_len,
        "auth_enabled":       True,
        "version": VERSION,
        "uptime_seconds": int(time.time() - app.state.start_time),
    }


@app.get("/api/metrics", tags=["System"],
          summary='Get request counters',
          description='Number of requests and errors, and the average response time, since the counters were created.',
          response_model=schemas.Metrics)
async def metrics(auth: AuthContext = Depends(require_auth)):
    m = get_all()
    n = int(m.get("total_requests", 0))
    errors = int(m.get("error_requests", 0))
    latency = m.get("total_latency_ms", 0.0)
    return {"total_requests": n, "error_requests": errors,
            "avg_latency_ms": round(latency / max(n, 1), 1)}


@app.get("/api/config", tags=["System"],
          summary='Get public settings',
          description='Settings that a web page needs to call this server. Needs no key.',
          response_model=schemas.Config)
async def config():
    return {
        "api_base_url": os.getenv("PUBLIC_API_BASE_URL", ""),
        "version": VERSION,
    }

# ── Key management ─────────────────────────────────────────────────────────

@app.post("/api/keys", tags=["Keys"],
          summary='Create a key',
          description='Makes a new API key. The answer is the only time the key is shown. Admin keys only.',
          response_model=schemas.NewKey)
async def create_api_key(
    body: schemas.KeyRequest,
    auth: AuthContext = Depends(require_admin),
):
    result = await create_key(name=body.name.strip() or "unnamed", tier=body.tier, created_by=auth.key_id, notes=body.notes)
    return result


@app.get("/api/keys", tags=["Keys"],
          summary='List keys',
          description='All keys without their secret part. Admin keys only.',
          response_model=schemas.KeyList)
async def list_api_keys(
    include_inactive: bool = Query(default=False, description="Also list revoked keys."),
    auth: AuthContext = Depends(require_admin),
):
    keys = await list_keys(include_inactive=include_inactive)
    return {"keys": keys, "total": len(keys)}


@app.delete("/api/keys/{key_id}", tags=["Keys"],
          summary='Revoke a key',
          description='The key stops working at once. You cannot revoke the key you are using. Admin keys only.',
          response_model=schemas.KeyRevoked,
          openapi_extra=errors.possible("bad_request", "not_found"))
async def revoke_api_key(
    key_id: str,
    auth:   AuthContext = Depends(require_admin),
):
    if key_id == auth.key_id:
        raise HTTPException(
            status_code=400,
            detail="Cannot revoke your own key. Use another admin key.",
        )
    ok = await revoke_key(key_id)
    if not ok:
        raise HTTPException(status_code=404, detail=f"Key '{key_id}' not found")
    return {"key_id": key_id, "status": "revoked"}


@app.get("/api/keys/me/usage", tags=["Keys"],
          summary='Get your usage',
          description='Requests per day and endpoint for the calling key.',
          response_model=schemas.MyUsage)
async def get_my_usage(
    days: int = Query(default=30, ge=1, le=90, description="How many days back."),
    auth: AuthContext = Depends(require_auth),
):
    usage = await get_usage(auth.key_id, days=days)
    return {
        "key_id": auth.key_id,
        "name":   auth.name,
        "tier":   auth.tier.name,
        "days":   days,
        "usage":  usage,
    }


@app.get("/api/keys/{key_id}/usage", tags=["Keys"],
          summary="Get a key's usage",
          description='Requests per day and endpoint for any key. Admin keys only.',
          response_model=schemas.KeyUsage)
async def get_key_usage(
    key_id: str,
    days:   int = Query(default=30, ge=1, le=90, description="How many days back."),
    auth:   AuthContext = Depends(require_admin),
):
    usage = await get_usage(key_id, days=days)
    return {"key_id": key_id, "days": days, "usage": usage}


@app.get("/", tags=["System"], summary="Links", description="Where to find the documentation. Needs no key.", response_model=schemas.Links)
def root():
    return {"name": "DeepTrace API", "version": VERSION, "documentation": "https://obstinix.github.io/deeptrace/docs/",
            "reference": "/docs", "openapi": "/openapi.json", "health": "/api/health"}
