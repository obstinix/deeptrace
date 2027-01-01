from __future__ import annotations

import json
import logging
from pathlib import Path

log = logging.getLogger(__name__)


def load_thresholds(checkpoint: str | Path, sha256: str) -> dict[str, float] | None:
    path = Path(checkpoint).parent / "thresholds.json"
    if not path.exists():
        return None
    data = json.loads(path.read_text(encoding="utf-8"))
    if data.get("checkpoint_sha256") != sha256:
        log.warning("%s belongs to another checkpoint and is ignored", path)
        return None
    return {"real_below": data["real_below"], "fake_above": data["fake_above"]}


def outcome(p_fake: float, thresholds: dict[str, float] | None) -> str | None:
    if thresholds is None:
        return None
    if p_fake >= thresholds["fake_above"]:
        return "likely_fake"
    return "likely_real" if p_fake < thresholds["real_below"] else "inconclusive"
