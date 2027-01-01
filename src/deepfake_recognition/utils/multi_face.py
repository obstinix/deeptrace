from __future__ import annotations

import math
from typing import Literal

VerdictStrategy = Literal["any_fake", "majority", "weighted", "confident"]


def normalise_face_result(raw: dict, include_crop: bool, include_explainability: bool) -> dict:
    out = {k: v for k, v in raw.items() if k not in ("crop_b64", "explainability")}

    if include_crop and "crop_b64" in raw:
        out["crop_b64"] = raw["crop_b64"]

    if include_explainability and "explainability" in raw:
        out["explainability"]        = raw["explainability"]
        out["explainability_method"] = raw.get("explainability_method")

    return out


def aggregate_verdict(
    face_results: list[dict],
    strategy: VerdictStrategy = "any_fake",
    confidence_threshold: float = 0.70,
) -> dict:
    if not face_results:
        return {
            "verdict":             "unknown",
            "strategy":            strategy,
            "fake_count":          0,
            "real_count":          0,
            "total_faces":         0,
            "fake_face_indices":   [],
            "aggregate_confidence": 0.0,
            "dissenting_faces":    [],
            "unanimity":           True,
        }

    fake_indices = [r["face_idx"] for r in face_results if r["prediction"] == "fake"]
    real_indices = [r["face_idx"] for r in face_results if r["prediction"] == "real"]
    n_fake = len(fake_indices)
    n_real = len(real_indices)
    n_total = len(face_results)


    if strategy == "any_fake":
        verdict = "fake" if n_fake > 0 else "real"

    elif strategy == "majority":
        verdict = "fake" if n_fake > n_total / 2 else "real"

    elif strategy == "weighted":
        weighted_fake_score = 0.0
        total_weight        = 0.0
        for r in face_results:
            bbox   = r.get("bbox", {})
            w      = bbox.get("width",  1)
            h      = bbox.get("height", 1)
            weight = math.sqrt(w * h)
            fake_p = r.get("probabilities", {}).get("fake", 0.0)
            weighted_fake_score += weight * fake_p
            total_weight        += weight
        normalised = weighted_fake_score / (total_weight + 1e-6)
        verdict    = "fake" if normalised > 0.5 else "real"

    elif strategy == "confident":
        verdict = "real"
        for r in face_results:
            fake_p = r.get("probabilities", {}).get("fake", 0.0)
            if fake_p >= confidence_threshold:
                verdict = "fake"
                break

    else:
        raise ValueError(f"Unknown verdict strategy: '{strategy}'. "
                         f"Valid: any_fake, majority, weighted, confident")


    majority_label = "fake" if n_fake >= n_real else "real"
    dissenting     = [r["face_idx"] for r in face_results
                      if r["prediction"] != majority_label]

    conf_scores = [r["confidence"] for r in face_results]
    agg_conf    = round(sum(conf_scores) / len(conf_scores), 4) if conf_scores else 0.0

    return {
        "verdict":              verdict,
        "strategy":             strategy,
        "fake_count":           n_fake,
        "real_count":           n_real,
        "total_faces":          n_total,
        "fake_face_indices":    fake_indices,
        "real_face_indices":    real_indices,
        "aggregate_confidence": agg_conf,
        "dissenting_faces":     dissenting,
        "unanimity":            len(set(r["prediction"] for r in face_results)) == 1,
    }


def build_spatial_index(
    face_results: list[dict],
    image_width: int,
    image_height: int,
) -> list[dict]:
    spatial = []
    for r in face_results:
        bbox = r.get("bbox", {})
        x1   = bbox.get("x1", 0)
        y1   = bbox.get("y1", 0)
        x2   = bbox.get("x2", 0)
        y2   = bbox.get("y2", 0)
        w    = bbox.get("width",  1)
        h    = bbox.get("height", 1)

        nx1 = x1 / (image_width  + 1e-6)
        ny1 = y1 / (image_height + 1e-6)
        nx2 = x2 / (image_width  + 1e-6)
        ny2 = y2 / (image_height + 1e-6)

        frac = (w * h) / (image_width * image_height + 1e-6)
        if frac >= 0.10:
            size_cat = "large"
        elif frac >= 0.03:
            size_cat = "medium"
        else:
            size_cat = "small"

        spatial.append({
            "face_idx":     r["face_idx"],
            "nx1": round(nx1, 4), "ny1": round(ny1, 4),
            "nx2": round(nx2, 4), "ny2": round(ny2, 4),
            "size_category": size_cat,
        })

    return spatial


def build_group_response(
    face_results: list[dict],
    detections: list,
    annotated_b64: str | None,
    arch: str,
    image_width: int,
    image_height: int,
    strategy: VerdictStrategy = "any_fake",
    confidence_threshold: float = 0.70,
    include_crops: bool = True,
    include_explainability: bool = False,
) -> dict:
    aggregate  = aggregate_verdict(face_results, strategy, confidence_threshold)
    spatial    = build_spatial_index(face_results, image_width, image_height)
    normalised = [
        normalise_face_result(r, include_crops, include_explainability)
        for r in face_results
    ]

    spatial_by_idx = {s["face_idx"]: s for s in spatial}
    for r in normalised:
        s = spatial_by_idx.get(r["face_idx"], {})
        r["spatial"] = {k: v for k, v in s.items() if k != "face_idx"}

    return {
        "prediction":  aggregate["verdict"],
        "confidence":  aggregate["aggregate_confidence"],
        "architecture": arch,
        "mode":         "multi_face",

        "aggregate":   aggregate,

        "faces_detected":  len(detections),
        "faces_analysed":  len(face_results),
        "face_results":    normalised,

        "annotated_image": annotated_b64,

        "image_width":  image_width,
        "image_height": image_height,
    }
