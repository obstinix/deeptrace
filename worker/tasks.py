"""
worker/tasks.py

DeepTrace Celery tasks.

analyse_video(job_id, video_path, model, options)
  → Extracts frames, runs visual + audio + ensemble inference,
    reports progress to Redis, stores result in Redis.

The task receives a file path (not raw bytes) — the API endpoint saves
the upload to the shared /tmp/deeptrace_jobs/ directory before submitting.
"""
from __future__ import annotations

import logging
import os
import sys
import time
from contextlib import suppress
from pathlib import Path
from typing import Any

# Ensure src is importable in worker process
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))
sys.path.insert(0, str(Path(__file__).parent.parent))

from celery import Task
from celery.exceptions import Ignore, SoftTimeLimitExceeded
from celery_app import celery_app

from worker.progress import JobCancelled, ProgressReporter
from worker.storage import is_cancelled, push_progress, set_error, set_result

# ---------------------------------------------------------------------------
# Worker-local model registry
# Each worker process initialises models once on first use (lazy).
# ---------------------------------------------------------------------------

log = logging.getLogger("deeptrace.worker")


class UnreadableVideo(RuntimeError):
    pass


class NoFaceFound(RuntimeError):
    pass


AUDIO_CHECKPOINT = "checkpoints/aasist/best.pth"

_worker_models: dict[str, Any] = {}
_worker_audio_pipeline          = None
_worker_ensemble_scorer         = None


def _get_model(arch: str):
    """Lazy-load and cache a visual model in the worker process."""
    global _worker_models
    if arch not in _worker_models:
        import torch

        from deepfake_recognition.checkpoint import file_sha256, load_model
        from deepfake_recognition.utils.calibration import TemperatureScaler
        from deepfake_recognition.utils.model_factory import SUPPORTED_ARCHITECTURES
        from deepfake_recognition.utils.outcomes import load_thresholds

        ckpt_path = SUPPORTED_ARCHITECTURES.get(arch)
        if not ckpt_path:
            raise RuntimeError(f"Unknown model '{arch}'")

        device = torch.device("cuda" if torch.cuda.device_count() else "cpu")
        model, meta = load_model(ckpt_path, device, architecture=arch)

        temp_path = Path(ckpt_path).parent / "temperature.json"
        calibrator = (TemperatureScaler.load(str(temp_path), checkpoint=ckpt_path)
                      if temp_path.exists() else None)

        _worker_models[arch] = {
            "model":      model,
            "calibrator": calibrator,
            "device":     device,
            "input_size": meta["preprocess"]["input_size"],
            "thresholds": load_thresholds(ckpt_path, file_sha256(ckpt_path)),
        }
    return _worker_models[arch]


def _get_audio_pipeline():
    global _worker_audio_pipeline
    if _worker_audio_pipeline is None:
        from deepfake_recognition.audio.audio_pipeline import AudioPipeline
        p = AudioPipeline(
            checkpoint_path=AUDIO_CHECKPOINT,
            device=__import__("torch").device("cpu"),
        )
        p.load()
        _worker_audio_pipeline = p
    return _worker_audio_pipeline


def _get_ensemble():
    global _worker_ensemble_scorer
    if _worker_ensemble_scorer is None:
        from deepfake_recognition.utils.ensemble import EnsembleScorer
        _worker_ensemble_scorer = EnsembleScorer(
            weights_path="checkpoints/ensemble/weights.json"
        )
    return _worker_ensemble_scorer


# ---------------------------------------------------------------------------
# Frame extraction
# ---------------------------------------------------------------------------

def _extract_frames(
    video_path: str,
    sample_every_n_sec: float,
    max_frames:         int,
    reporter:           ProgressReporter,
) -> list[Any]:
    """
    Extract frames from a video file using OpenCV.
    Returns a list of PIL Images.
    """
    import cv2
    from PIL import Image as PILImage

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise UnreadableVideo("The file could not be read as a video.")

    fps        = cap.get(cv2.CAP_PROP_FPS) or 25.0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    hop        = max(1, int(fps * sample_every_n_sec))
    duration_s = total_frames / fps

    reporter.update(
        "extracting_frames", pct=5,
        message=f"Extracting frames ({duration_s:.0f}s video, "
                f"sampling every {sample_every_n_sec}s)…",
        data={"duration_sec": round(duration_s, 1), "fps": round(fps, 1)},
    )

    frames = []
    frame_idx = 0
    while len(frames) < max_frames:
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
        ok, bgr = cap.read()
        if not ok:
            break
        rgb   = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        frame = PILImage.fromarray(rgb)
        frames.append(frame)
        frame_idx += hop

    cap.release()
    reporter.update(
        "extracting_frames", pct=15,
        message=f"Extracted {len(frames)} frames",
        data={"frames_extracted": len(frames)},
    )
    return frames


# ---------------------------------------------------------------------------
# Visual inference
# ---------------------------------------------------------------------------

def _crop_faces(frames: list[Any], reporter: ProgressReporter) -> list[Any]:
    """The largest face of every frame that has one, as aligned crops."""
    from deepfake_recognition.utils.face_pipeline import FacePipeline

    pipeline = FacePipeline()
    crops = []
    try:
        for frame in frames:
            faces = pipeline.detect(frame)
            if faces:
                crops.append(pipeline.crop(frame, max(faces, key=lambda f: f.area)))
    finally:
        pipeline.close()
    reporter.update(
        "finding_faces", pct=20,
        message=f"Found a face in {len(crops)}/{len(frames)} frames",
        data={"frames_with_face": len(crops)},
    )
    if not crops:
        raise NoFaceFound("No face found in the sampled frames, so the video was not scored.")
    return crops


def _run_visual_inference(
    crops:    list[Any],
    arch:     str,
    reporter: ProgressReporter,
) -> dict[str, Any]:
    """Score aligned face crops and average their logits into one video score."""
    import torch

    from deepfake_recognition.labels import p_fake
    from deepfake_recognition.preprocess import to_tensor
    from deepfake_recognition.utils.outcomes import outcome

    entry  = _get_model(arch)
    model  = entry["model"]
    cal    = entry["calibrator"]
    device = entry["device"]

    def score(logits):
        return p_fake(cal.calibrate(logits) if cal is not None else torch.softmax(logits, dim=1))

    batch_size  = 16
    all_logits  = []
    n_frames    = len(crops)

    for i in range(0, n_frames, batch_size):
        tensors = torch.stack([to_tensor(c, entry["input_size"]) for c in crops[i : i + batch_size]])
        with torch.no_grad():
            all_logits.append(model(tensors.to(device)))

        pct = 20 + int((i / n_frames) * 40)
        reporter.update(
            "visual_inference", pct=pct,
            message=f"Visual inference: {min(i + batch_size, n_frames)}/{n_frames} frames",
        )

    logits = torch.cat(all_logits)
    all_fake_p = score(logits).cpu().tolist()
    # Same rule as evaluation: average the frame logits, then convert to a probability.
    mean_fake = float(score(logits.mean(dim=0, keepdim=True))[0])
    fake_frames = sum(1 for p in all_fake_p if p > 0.5)
    real_frames = n_frames - fake_frames

    reporter.update(
        "visual_inference", pct=60,
        message=f"Visual: {fake_frames}/{n_frames} frames fake "
                f"(P={mean_fake:.3f})",
        data={
            "frames_analysed": n_frames,
            "fake_frames": fake_frames,
            "real_frames": real_frames,
            "mean_fake_prob": round(mean_fake, 4),
        },
    )
    return {
        "prediction":    "fake" if mean_fake > 0.5 else "real",
        "outcome":       outcome(mean_fake, entry["thresholds"]),
        "fake_prob":     round(mean_fake, 4),
        "real_prob":     round(1 - mean_fake, 4),
        "frames_analysed": n_frames,
        "fake_frames":   fake_frames,
        "real_frames":   real_frames,
        "per_frame_probs": [round(p, 4) for p in all_fake_p],
    }


def delete_video(video_path: str | None) -> None:
    if video_path:
        with suppress(OSError):
            os.unlink(video_path)


class VideoAnalysisTask(Task):
    abstract = True

    def on_failure(self, exc, task_id, args, kwargs, einfo):
        delete_video(kwargs.get("video_path"))
        known = isinstance(exc, NoFaceFound | UnreadableVideo | SoftTimeLimitExceeded)
        message = "The video took longer than 10 minutes to examine." if isinstance(exc, SoftTimeLimitExceeded) else str(exc)
        if not known:
            log.error("job %s failed: %s", kwargs["job_id"], exc)
            message = "The video could not be examined because of a problem on the server."
        set_error(kwargs["job_id"], message)
        push_progress(kwargs["job_id"], {"stage": "error", "pct": 100, "message": message})


def combine_models(crops: list[Any], model: str, first: float, reporter: ProgressReporter) -> tuple[dict, dict[str, float]]:
    from deepfake_recognition.utils.model_factory import SUPPORTED_ARCHITECTURES

    scores = {model: first}
    for position, arch in enumerate(name for name in SUPPORTED_ARCHITECTURES if name != model):
        reporter.update("ensemble_inference", pct=60 + position * 5, message=f"Scoring with {arch}")
        try:
            scores[arch] = _run_visual_inference(crops, arch, reporter)["fake_prob"]
        except (JobCancelled, SoftTimeLimitExceeded):
            raise
        except Exception as error:
            log.warning("%s was left out of the ensemble: %s", arch, error)
    combined = _get_ensemble().score(scores)
    reporter.update("ensemble_inference", pct=72, message=f"Combined {len(scores)} models")
    return combined, scores


def analyse_audio(video_path: str, reporter: ProgressReporter) -> tuple[dict, float | None]:
    if not Path(AUDIO_CHECKPOINT).exists():
        return {"has_audio": None, "error": "Not analysed: no audio checkpoint is installed."}, None
    reporter.update("audio_analysis", pct=75, message="Analysing the sound")
    try:
        result = _get_audio_pipeline().analyse_file(video_path)
    except SoftTimeLimitExceeded:
        raise
    except Exception as error:
        log.warning("audio analysis failed: %s", error)
        return {"has_audio": None, "error": "The sound could not be analysed."}, None
    return result.to_dict(), result.spoof_prob if result.has_audio and not result.error else None


def examine(job_id: str, video_path: str, model: str, sample_every_n_sec: float, max_frames: int,
            fusion_strategy: str, run_ensemble: bool) -> dict[str, Any]:
    from deepfake_recognition.audio.audio_fusion import fuse_verdicts
    from deepfake_recognition.utils.outcomes import outcome

    started = time.perf_counter()
    reporter = ProgressReporter(job_id)
    reporter.update("started", pct=0, message="Job started")
    if not Path(video_path).exists():
        raise UnreadableVideo("The uploaded video is no longer on the server.")
    frames = _extract_frames(video_path, sample_every_n_sec, max_frames, reporter)
    if not frames:
        raise UnreadableVideo("No frames could be read from the video.")
    crops = _crop_faces(frames, reporter)
    visual = _run_visual_inference(crops, model, reporter)
    scores, combined = {model: visual["fake_prob"]}, {}
    if run_ensemble:
        combined, scores = combine_models(crops, model, visual["fake_prob"], reporter)
    audio, spoof = analyse_audio(video_path, reporter)
    p_fake = combined.get("ensemble_fake_prob", visual["fake_prob"])
    fusion = fuse_verdicts(visual_fake_prob=p_fake, audio_spoof_prob=spoof, strategy=fusion_strategy)
    elapsed = round(time.perf_counter() - started, 2)
    reporter.update("done", pct=100, message=f"Finished in {elapsed:.1f} s")
    return {
        "prediction": fusion["verdict"],
        "outcome": None if combined else outcome(visual["fake_prob"], _get_model(model)["thresholds"]),
        "p_fake": round(p_fake, 4),
        "confidence": fusion["confidence"],
        "mode": "video_multimodal_async",
        "architecture": model,
        "visual_result": visual,
        "audio_result": audio,
        "ensemble": combined,
        "member_probs": {name: round(value, 4) for name, value in scores.items()},
        "fusion": fusion,
        "job_id": job_id,
        "elapsed_sec": elapsed,
    }


@celery_app.task(bind=True, base=VideoAnalysisTask, name="worker.tasks.analyse_video", queue="video",
                 max_retries=2, default_retry_delay=10, soft_time_limit=600, time_limit=660)
def analyse_video(self, job_id: str, video_path: str, model: str = "efficientnet_b0", sample_every_n_sec: float = 5.0,
                  max_frames: int = 120, fusion_strategy: str = "weighted", run_ensemble: bool = False) -> dict[str, Any]:
    try:
        if is_cancelled(job_id):
            raise JobCancelled(job_id)
        result = examine(job_id, video_path, model, sample_every_n_sec, max_frames, fusion_strategy, run_ensemble)
    except JobCancelled:
        delete_video(video_path)
        raise Ignore() from None
    except (NoFaceFound, UnreadableVideo, SoftTimeLimitExceeded):
        raise
    except Exception as error:
        log.warning("job %s failed and may be tried again", job_id, exc_info=error)
        raise self.retry(exc=error) from error
    set_result(job_id, result)
    delete_video(video_path)
    return {"job_id": job_id, "p_fake": result["p_fake"]}
