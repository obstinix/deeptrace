from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT)]

from scripts.record_api import FIXTURES, server

REFUSED = {"POST /api/predict/audio": "503", "POST /api/ensemble/reload": "404"}
FILES = {"cURL": "example.sh", "Python": "example.py", "JavaScript": "example.mjs", "Go": "example.go"}


def commands(language: str, folder: Path) -> list[str]:
    path = str(folder / FILES[language])
    return {"cURL": ["bash", path], "Python": [sys.executable, path], "JavaScript": ["node", path], "Go": ["go", "run", path]}[language]


class Ids:
    def __init__(self, url: str, key: str):
        self.client = httpx.Client(base_url=url, headers={"X-API-Key": key}, timeout=120)

    def fill(self, code: str) -> str:
        if "JOB_ID" in code:
            code = code.replace("JOB_ID", self.explanation() if "/api/explain/" in code else self.video())
        if "WEBHOOK_ID" in code:
            code = code.replace("WEBHOOK_ID", self.post("/api/webhooks", json={"url": "https://example.com/hook"})["id"])
        if "/api/keys/KEY_ID" in code:
            code = code.replace("KEY_ID", self.post("/api/keys", json={"name": "example"})["id"])
        return code

    def post(self, path: str, **request: object) -> dict:
        answer = self.client.post(path, **request)
        answer.raise_for_status()
        return answer.json()

    def video(self) -> str:
        return self.post("/api/predict/video", files={"file": ("clip.webm", (FIXTURES / "two_faces.webm").read_bytes(), "video/webm")})["job_id"]

    def explanation(self) -> str:
        files = {"file": ("photo.jpg", (FIXTURES / "group_2face.jpg").read_bytes(), "image/jpeg")}
        return self.post("/api/explain", params={"lime_samples": 50}, files=files)["job_id"]

    def tidy(self) -> None:
        for webhook in self.client.get("/api/webhooks").json()["webhooks"]:
            self.client.delete(f"/api/webhooks/{webhook['id']}")


def main() -> None:
    parser = argparse.ArgumentParser(description=(
        "Run every code example of the API reference against a real server, in all four languages. "
        "Needs Redis, curl, Node.js 22 and Go."))
    parser.add_argument("--port", type=int, default=8125, help="a free port for the API")
    args = parser.parse_args()
    printed = subprocess.run(["node", "--experimental-strip-types", "--disable-warning=ExperimentalWarning", "scripts/print-examples.mjs"],
                             cwd=ROOT / "site", capture_output=True, text=True, check=True, encoding="utf-8").stdout
    examples = json.loads(printed)
    failures, count = [], 0
    with server(args.port) as (url, key), tempfile.TemporaryDirectory() as name:
        folder = Path(name)
        shutil.copy(ROOT / "site" / "public" / "samples" / "stylegan.jpg", folder / "photo.jpg")
        shutil.copy(FIXTURES / "two_faces.webm", folder / "clip.mp4")
        (folder / "voice.wav").write_bytes(b"RIFF")
        ids = Ids(url, key)
        environment = {**os.environ, "DEEPTRACE_URL": url, "DEEPTRACE_KEY": key}
        for example in examples:
            for language, code in example["code"].items():
                ids.tidy()
                (folder / FILES[language]).write_text(ids.fill(code), encoding="utf-8")
                done = subprocess.run(commands(language, folder), cwd=folder, env=environment, capture_output=True, text=True, timeout=300)
                output, count = done.stdout + done.stderr, count + 1
                wanted = REFUSED.get(example["name"])
                refused = '"error":{' in output.replace(" ", "") and '"hint"' in output or done.returncode != 0
                if refused != bool(wanted):
                    failures.append(f"{example['name']} in {language}: {output.strip()[-400:]}")
            print(f"ran {example['name']}", flush=True)
    if failures:
        raise SystemExit("\n\n".join(failures))
    print(f"{count} examples ran")


if __name__ == "__main__":
    main()
