from __future__ import annotations

from typing import Literal

FusionStrategy = Literal["visual_only", "audio_only", "weighted", "conflict_flag"]

DEFAULT_VISUAL_WEIGHT = 0.6
DEFAULT_AUDIO_WEIGHT  = 0.4


def fuse_verdicts(
    visual_fake_prob:    float | None,
    audio_spoof_prob:    float | None,
    strategy:            FusionStrategy = "weighted",
    visual_weight:       float = DEFAULT_VISUAL_WEIGHT,
    audio_weight:        float = DEFAULT_AUDIO_WEIGHT,
    conflict_threshold:  float = 0.3,
) -> dict:
    if visual_fake_prob is None and audio_spoof_prob is None:
        return {
            "verdict":             "unknown",
            "confidence":          0.0,
            "strategy":            strategy,
            "visual_fake_prob":    None,
            "audio_spoof_prob":    None,
            "conflict":            False,
            "conflict_description": None,
        }

    if visual_fake_prob is None:
        strategy = "audio_only"
    elif audio_spoof_prob is None:
        strategy = "visual_only"

    conflict            = False
    conflict_description = None

    if strategy == "visual_only":
        p       = visual_fake_prob
        verdict = "fake" if p > 0.5 else "real"
        conf    = round(max(p, 1 - p), 4)

    elif strategy == "audio_only":
        p       = audio_spoof_prob
        verdict = "spoof" if p > 0.5 else "bonafide"
        conf    = round(max(p, 1 - p), 4)

    elif strategy == "weighted":
        total   = visual_weight + audio_weight
        vw      = visual_weight / total
        aw      = audio_weight  / total
        fused_p = vw * visual_fake_prob + aw * audio_spoof_prob
        verdict = "fake" if fused_p > 0.5 else "real"
        conf    = round(max(fused_p, 1 - fused_p), 4)

        delta = abs(visual_fake_prob - audio_spoof_prob)
        if delta >= conflict_threshold:
            conflict = True
            v_label  = "fake" if visual_fake_prob > 0.5 else "real"
            a_label  = "spoof" if audio_spoof_prob > 0.5 else "bonafide"
            v_is_fake = (v_label == "fake")
            a_is_spoof = (a_label == "spoof")
            if v_is_fake != a_is_spoof:
                conflict_description = (
                    f"Visual says {v_label} ({visual_fake_prob:.0%}), "
                    f"audio says {a_label} ({audio_spoof_prob:.0%}). "
                    f"Manual review recommended."
                )

    elif strategy == "conflict_flag":
        v_fake     = visual_fake_prob > 0.5
        a_spoof    = audio_spoof_prob > 0.5
        if v_fake == a_spoof:
            verdict = "fake" if v_fake else "real"
            conf    = round((visual_fake_prob + audio_spoof_prob) / 2, 4)
        else:
            verdict = "uncertain"
            conf    = 0.0
            conflict = True
            conflict_description = (
                f"Visual: {'fake' if v_fake else 'real'} "
                f"({visual_fake_prob:.0%}) vs "
                f"Audio: {'spoof' if a_spoof else 'bonafide'} "
                f"({audio_spoof_prob:.0%}). "
                "Modalities disagree — further investigation required."
            )
    else:
        raise ValueError(f"Unknown fusion strategy: '{strategy}'")

    return {
        "verdict":              verdict,
        "confidence":           conf,
        "strategy":             strategy,
        "visual_fake_prob":     round(visual_fake_prob,  4) if visual_fake_prob  is not None else None,
        "audio_spoof_prob":     round(audio_spoof_prob,  4) if audio_spoof_prob  is not None else None,
        "conflict":             conflict,
        "conflict_description": conflict_description,
    }
