from __future__ import annotations

import numpy as np
import torch

from deepfake_recognition.audio.audio_fusion import fuse_verdicts
from deepfake_recognition.audio.audio_model import AASIST
from deepfake_recognition.audio.audio_pipeline import AudioPipeline, SegmentResult


def test_aasist_architecture():
    model = AASIST()
    x = torch.randn(2, 1, 64000)
    logits = model(x)
    assert logits.shape == (2, 2)


def test_waveform_segmentation():
    wav = np.zeros(160000, dtype=np.float32)
    segments = AudioPipeline.segment_waveform(
        wav, segment_samples=64000, hop_samples=32000
    )
    assert len(segments) == 5
    assert segments[0][0] == 0
    assert segments[1][0] == 32000
    assert segments[2][0] == 64000
    assert segments[3][0] == 96000
    assert segments[4][0] == 128000


def test_waveform_segmentation_short():
    wav = np.ones(32000, dtype=np.float32)
    segments = AudioPipeline.segment_waveform(
        wav, segment_samples=64000, hop_samples=32000
    )
    assert len(segments) == 1
    assert segments[0][0] == 0
    assert len(segments[0][1]) == 64000
    assert np.all(segments[0][1][:32000] == 1.0)
    assert np.all(segments[0][1][32000:] == 0.0)


def test_audio_pipeline_aggregation():
    pipeline = AudioPipeline(aggregate="mean")
    segs = [
        SegmentResult(0, 0.0, 4.0, "bonafide", 0.1, 0.9, 0.9),
        SegmentResult(1, 2.0, 6.0, "spoof",    0.8, 0.2, 0.8),
    ]
    verdict, conf, mean_s, mean_b = pipeline._aggregate(segs)
    assert verdict == "bonafide"
    assert conf == 0.55
    assert mean_s == 0.45

    pipeline.aggregate = "majority"
    verdict, conf, _, _ = pipeline._aggregate(segs)
    assert verdict == "bonafide"

    pipeline.aggregate = "max_spoof"
    verdict, conf, _, _ = pipeline._aggregate(segs)
    assert verdict == "spoof"
    assert conf == 0.8


def test_verdict_fusion_weighted():
    res = fuse_verdicts(
        visual_fake_prob=0.8,
        audio_spoof_prob=0.2,
        strategy="weighted",
    )
    assert res["verdict"] == "fake"
    assert res["confidence"] == 0.56
    assert res["conflict"] is True
    assert "Visual says fake" in res["conflict_description"]


def test_verdict_fusion_conflict_flag():
    res = fuse_verdicts(
        visual_fake_prob=0.9,
        audio_spoof_prob=0.1,
        strategy="conflict_flag",
    )
    assert res["verdict"] == "uncertain"
    assert res["confidence"] == 0.0
    assert res["conflict"] is True


def test_verdict_fusion_fallback():
    res = fuse_verdicts(
        visual_fake_prob=0.7,
        audio_spoof_prob=None,
        strategy="weighted",
    )
    assert res["verdict"] == "fake"
    assert res["confidence"] == 0.7
    assert res["strategy"] == "visual_only"

    res2 = fuse_verdicts(
        visual_fake_prob=None,
        audio_spoof_prob=0.3,
        strategy="weighted",
    )
    assert res2["verdict"] == "bonafide"
    assert res2["confidence"] == 0.7
    assert res2["strategy"] == "audio_only"
