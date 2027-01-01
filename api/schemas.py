from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

Label = Literal["real", "fake"]
Outcome = Literal["likely_real", "inconclusive", "likely_fake"]
Architecture = Literal["efficientnet_b0", "efficientnet_b3", "vit_b16"]
Tier = Literal["free", "pro", "admin"]

OUTCOME = ("likely_real, inconclusive or likely_fake, from the limits chosen for this model. likely_real only means that no traces of "
           "StyleGAN were found. null if the model has no limits.")
P_FAKE = "The calibrated score from 0 to 1. Higher means more like the StyleGAN fakes the model learned from."
MILLISECONDS = "Time taken on the server, in milliseconds."
DATA_URI = "A picture as a data: address, or null."


class Answer(BaseModel):
    model_config = ConfigDict(protected_namespaces=(), populate_by_name=True)


class Caller(Answer):
    key_id: str = Field(description="The id of the key that made the request.")
    tier: Tier


class Signed(Answer):
    caller: Caller = Field(alias="_auth", description="Which key was used.")


class Box(Answer):
    x1: int = Field(description="Left edge in pixels.")
    y1: int = Field(description="Top edge in pixels.")
    x2: int = Field(description="Right edge in pixels.")
    y2: int = Field(description="Bottom edge in pixels.")
    width: int
    height: int


class Keypoints(Answer):
    right_eye: list[int] = Field(description="x and y in pixels. Right and left are the person's own.")
    left_eye: list[int]
    nose_tip: list[int]
    mouth_right: list[int]
    mouth_left: list[int]


class Probabilities(Answer):
    fake: float
    real: float


class Thresholds(Answer):
    real_below: float = Field(description="Scores under this are likely_real.")
    fake_above: float = Field(description="Scores from this value up are likely_fake.")


class ModelUsed(Answer):
    architecture: Architecture
    sha256: str | None = Field(description="Fingerprint of the model file.")
    thresholds: Thresholds | None


class Calibration(Answer):
    calibrated: bool = Field(description="Whether the score was calibrated for this model file.")
    temperature: float
    ece_improvement: float | None = Field(description="How much calibration lowered the expected calibration error.")


class Face(Answer):
    face_idx: int = Field(description="Position in the list of faces, from 0.")
    bbox: Box
    keypoints: Keypoints
    detection_confidence: float = Field(description="How sure the face finder is, from 0 to 1.")
    prediction: Label = Field(description="fake if the score is above 0.5.")
    outcome: Outcome | None = Field(description=OUTCOME)
    p_fake: float = Field(description=P_FAKE)
    confidence: float = Field(description="The larger of the two probabilities.")
    probabilities: Probabilities
    explainability: str | None = Field(default=None, description="The heatmap over the face. " + DATA_URI)
    explainability_method: str | None = None
    explainability_meta: dict[str, Any] = Field(default_factory=dict, description="Details of the heatmap.")
    inference_time_ms: float = Field(description=MILLISECONDS)
    crop_b64: str | None = Field(default=None, description="The aligned face that was scored. " + DATA_URI)


class ImageResult(Signed):
    label: Label = Field(description="Same as prediction, for older clients.")
    prediction: Label = Field(description="fake if any face scores above 0.5.")
    outcome: Outcome | None = Field(description=OUTCOME + " The most suspicious face decides.")
    p_fake: float = Field(description=P_FAKE + " The highest of all faces.")
    model: ModelUsed
    confidence: float
    architecture: Architecture
    processing_ms: float = Field(description=MILLISECONDS)
    inference_time_ms: float = Field(description="Same as processing_ms, for older clients.")
    mode: Literal["face_detect", "pre_cropped"]
    faces_detected: int
    faces_analysed: int
    fake_face_indices: list[int]
    face_results: list[Face]
    annotated_image: str | None = Field(description="The photo with a box around every face. " + DATA_URI)
    calibration: Calibration
    gradcam_image: str | None = Field(description="Same as explainability, for older clients.")
    explainability: str | None = Field(description="The heatmap of the first face. " + DATA_URI)
    explainability_method: str | None
    explainability_meta: dict[str, Any]
    probabilities: Probabilities = Field(description="The probabilities of the first face.")


class EnsembleScore(Answer):
    ensemble_fake_prob: float
    ensemble_verdict: Label
    ensemble_confidence: float
    strategy: str
    weights_used: dict[str, float] | None = Field(default=None, description="The share of every model.")
    member_contributions: dict[str, float] | None = None
    disagreement: float = Field(description="Standard deviation of the models' scores. 0 means that they agree.")
    n_members: int


class EnsembleDecision(EnsembleScore):
    threshold: float
    verdict: Label
    confidence: float


class EnsembleFace(Answer):
    face_idx: int
    bbox: Box
    prediction: Label
    fake_prob: float
    per_model: dict[str, float]


class EnsembleMember(Answer):
    fake_prob: float
    real_prob: float
    verdict: Label
    temperature: float
    calibrated: bool
    params: int = Field(description="Number of parameters.")


class EnsembleResult(Signed):
    prediction: Label
    confidence: float
    mode: Literal["ensemble"]
    faces_detected: int
    top_face_idx: int = Field(description="The most suspicious face. It decides the prediction.")
    face_results: list[EnsembleFace]
    ensemble: EnsembleDecision
    per_model: dict[str, EnsembleMember]
    n_models_loaded: int
    calibration_applied: bool


class Spatial(Answer):
    nx1: float = Field(description="Left edge as a share of the picture's width.")
    ny1: float
    nx2: float
    ny2: float
    size_category: Literal["large", "medium", "small"]


class GroupFace(Face):
    spatial: Spatial


class GroupTotals(Answer):
    verdict: Label
    strategy: str
    fake_count: int
    real_count: int
    total_faces: int
    fake_face_indices: list[int]
    real_face_indices: list[int]
    aggregate_confidence: float
    dissenting_faces: list[int] = Field(description="Faces with the less common prediction.")
    unanimity: bool


class GroupResult(Signed):
    prediction: Label = Field(description="The verdict for the whole picture, by the chosen strategy.")
    confidence: float
    architecture: Architecture
    mode: Literal["multi_face"]
    aggregate: GroupTotals
    faces_detected: int
    faces_analysed: int
    face_results: list[GroupFace]
    annotated_image: str | None = Field(description=DATA_URI)
    image_width: int
    image_height: int


class Fusion(Answer):
    verdict: str
    confidence: float
    strategy: str
    visual_fake_prob: float | None
    audio_spoof_prob: float | None
    conflict: bool
    conflict_description: str | None


class AudioSegment(Answer):
    segment_idx: int
    start_sec: float
    end_sec: float
    prediction: str
    spoof_prob: float
    bonafide_prob: float
    confidence: float


class AudioResult(Answer):
    has_audio: bool | None = Field(description="null if the sound was not analysed.")
    error: str | None = None
    prediction: str | None = None
    confidence: float | None = None
    spoof_prob: float | None = None
    bonafide_prob: float | None = None
    duration_sec: float | None = None
    segments_analysed: int | None = None
    spoof_segments: int | None = None
    bonafide_segments: int | None = None
    inference_time_ms: float | None = None
    segment_results: list[AudioSegment] | None = None


class AudioAnswer(Signed):
    prediction: str = Field(description="spoof or bonafide.")
    confidence: float
    mode: Literal["audio_only"]
    audio_result: AudioResult


class VisualResult(Answer):
    prediction: Label
    outcome: Outcome | None = Field(default=None, description=OUTCOME)
    fake_prob: float = Field(description="The score of the whole video: the frames' raw outputs are averaged first.")
    real_prob: float
    frames_analysed: int = Field(description="Frames that show a face.")
    fake_frames: int
    real_frames: int
    per_frame_probs: list[float] | None = Field(default=None, description="The score of every examined frame, in order.")


class FrameScore(Answer):
    frame_idx: int
    label: Label
    prob_fake: float


class VideoNow(Signed):
    prediction: str
    label: str = Field(description="Same as prediction, for older clients.")
    confidence: float
    architecture: Architecture
    mode: Literal["video_multimodal"]
    processing_ms: float = Field(description=MILLISECONDS)
    frame_predictions: list[FrameScore]
    visual_result: VisualResult
    audio_result: AudioResult
    fusion: Fusion


class VideoOptions(Answer):
    sample_every_n_sec: float
    max_frames: int
    fusion_strategy: str
    run_ensemble: bool


class VideoAccepted(Signed):
    job_id: str
    celery_id: str
    status: Literal["pending"]
    filename: str | None
    file_size: int = Field(description="Bytes received.")
    model: Architecture
    poll_url: str = Field(description="Ask here for the status.")
    cancel_url: str
    submitted_at: float = Field(description="Unix seconds.")
    options: VideoOptions


class Progress(Answer):
    stage: str
    pct: int = Field(description="0 to 100.")
    message: str
    data: dict[str, Any] | None = None
    ts: float = Field(description="Unix seconds.")


class VideoResult(Answer):
    error: str | None = Field(default=None, description="Why the job failed. The other fields are then missing.")
    prediction: str | None = None
    outcome: Outcome | None = Field(default=None, description=OUTCOME + " Also null if run_ensemble was on.")
    p_fake: float | None = Field(default=None, description=P_FAKE)
    confidence: float | None = None
    mode: str | None = None
    architecture: str | None = None
    visual_result: VisualResult | None = None
    audio_result: AudioResult | None = None
    ensemble: dict[str, Any] | None = None
    member_probs: dict[str, float] | None = None
    fusion: Fusion | None = None
    job_id: str | None = None
    elapsed_sec: float | None = None


JobStatus = Literal["pending", "running", "done", "error", "cancelled"]


class JobSummary(Answer):
    job_id: str
    status: JobStatus
    submitted: float = Field(description="Unix seconds.")
    filename: str
    model: str


class Job(JobSummary):
    completed: float | None = Field(description="Unix seconds, or null while it runs.")
    file_size: int
    celery_id: str | None
    progress: list[Progress] = Field(description="The latest 50 steps, newest first.")
    result: VideoResult | None = Field(description="null until the job has ended.")


class JobList(Answer):
    jobs: list[JobSummary]


class Cancelled(Answer):
    job_id: str
    status: JobStatus
    message: str | None = None


class ExplainAccepted(Signed):
    job_id: str
    status: Literal["pending"]
    method: Literal["lime", "shap"]
    model: Architecture
    poll_url: str
    cancel_url: str
    estimated_seconds: int = Field(description="A rough guess for a desktop processor.")


class Explanation(Answer):
    explainability: str | None = Field(description=DATA_URI)
    explainability_meta: dict[str, Any]


class ExplainJob(Answer):
    job_id: str
    status: JobStatus
    submitted: float = Field(description="Unix seconds.")
    completed: float | None
    result: Explanation | None
    error: str | None


class ComparedModel(Answer):
    error: str | None = Field(default=None, description="Why this model gave no score.")
    prediction: Label | None = None
    confidence: float | None = None
    probabilities: Probabilities | None = Field(default=None, description="The average over all faces.")
    face_results: list[Face] | None = None
    params: int | None = None
    explainability_method: str | None = None


class Comparison(Signed):
    models: dict[str, ComparedModel]
    consensus: Literal["real", "fake", "unknown"] = Field(description="The most common prediction.")
    agreement: bool
    faces_detected: int
    mode: Literal["face_detect", "pre_cropped"]
    annotated_image: str | None = Field(description=DATA_URI)
    ensemble: EnsembleScore | None


class ModelState(Answer):
    loaded: bool
    error: str | None
    sha256: str | None
    thresholds: Thresholds | None
    checkpoint: str
    params: int
    explainability_method: str
    calibrated: bool
    temperature: float | None


class ModelRequest(Answer):
    architecture: Architecture = Field(default="efficientnet_b0", description="Which model.")


class ReloadRequest(ModelRequest):
    checkpoint_path: str | None = Field(default=None, description="Another model file on the server. The usual one if left out.")


class CalibrationRequest(Answer):
    architecture: Architecture | Literal["all"] = "all"


class ModelLoaded(Answer):
    status: Literal["loaded", "reloaded"]
    architecture: Architecture
    checkpoint: str
    params: int


class CalibrationState(Answer):
    calibrated: bool
    temperature: float | None


class CalibrationReloaded(Answer):
    status: Literal["reloaded"]
    architectures: dict[str, CalibrationState]


class EnsembleReloaded(Answer):
    status: Literal["reloaded"]
    strategy: str
    weights: dict[str, float] | None


class Health(Answer):
    status: Literal["ok"]
    model_loaded: bool = Field(description="Models are loaded when they are first used.")
    audio_model_loaded: bool
    explain_queue_pending: int
    webhooks_enabled: bool = Field(description="Whether the server has a key for webhook secrets.")
    ensemble_strategy: str
    ensemble_members: list[str]
    redis_connected: bool = Field(description="Video jobs need Redis.")
    video_queue_depth: int = Field(description="Videos waiting for a worker, or -1 without Redis.")
    auth_enabled: bool
    version: str
    uptime_seconds: int


class Metrics(Answer):
    total_requests: int
    error_requests: int
    avg_latency_ms: float


class Config(Answer):
    api_base_url: str
    version: str


class KeyRequest(Answer):
    name: str = Field(min_length=1, max_length=100, examples=["my app"], description="A name that tells you where the key is used.")
    tier: Tier = Field(default="free", description="Decides the limits.")
    notes: str = Field(default="", max_length=500)


class KeyInfo(Answer):
    id: str
    name: str
    key_prefix: str = Field(description="The first characters after dt_, to recognise the key.")
    tier: Tier
    created_at: float = Field(description="Unix seconds.")
    created_by: str | None
    notes: str | None


class NewKey(KeyInfo):
    raw_key: str = Field(description="The key itself. It is shown only in this answer.")
    warning: str


class KeyListItem(KeyInfo):
    last_seen: float | None
    is_active: bool


class KeyList(Answer):
    keys: list[KeyListItem]
    total: int


class KeyRevoked(Answer):
    key_id: str
    status: Literal["revoked"]


class UsageDay(Answer):
    date: str
    endpoint: str
    requests: int
    bytes_in: int


class KeyUsage(Answer):
    key_id: str
    days: int
    usage: list[UsageDay]


class MyUsage(KeyUsage):
    name: str
    tier: Tier


class Links(Answer):
    name: Literal["DeepTrace API"]
    version: str
    documentation: str
    reference: str
    openapi: str
    health: str
