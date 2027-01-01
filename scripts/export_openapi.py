"""Write the API description that the website's reference page is built from.

    python scripts/export_openapi.py          # update site/src/data/openapi.json
    python scripts/export_openapi.py --check  # fail if it is out of date (used in CI)
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
from dataclasses import asdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT)]
OUT = ROOT / "site" / "src" / "data" / "openapi.json"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as folder:  # importing the API must not create its databases here
        os.environ.update(DEEPTRACE_DB_PATH=f"{folder}/keys.db", METRICS_DB_PATH=f"{folder}/metrics.db", DEEPTRACE_UPLOAD_DIR=f"{folder}/jobs")
        from api.auth.middleware import require_admin, require_auth
        from api.auth.tiers import TIERS
        from api.errors import CODES, possible
        from api.main import app

        spec = app.openapi()
        for route in app.routes:
            dependant = getattr(route, "dependant", None)
            if dependant is None:
                continue
            calls, queue = [], list(dependant.dependencies)
            while queue:
                d = queue.pop()
                calls.append(d.call)
                queue += d.dependencies
            names = [getattr(c, "__qualname__", "") for c in calls]
            access = ("admin" if require_admin in calls else "pro or admin" if any("require_feature" in n for n in names)
                      else "any key" if require_auth in calls else "public")
            for method in route.methods:
                operation = spec["paths"].get(route.path, {}).get(method.lower())
                if operation is not None:
                    operation["x-access"] = access
                    always = ["server_error"]
                    if access != "public":
                        always += ["unauthorized", "rate_limited"]
                    if access not in ("public", "any key"):
                        always.append("forbidden")
                    if operation.get("parameters") or operation.get("requestBody"):
                        always.append("invalid_request")
                    operation["x-errors"] = possible(*always, *operation.get("x-errors", []))["x-errors"]
        spec["x-error-codes"] = {code: {"status": status, "meaning": meaning} for code, (status, meaning) in CODES.items()}
        spec["x-tiers"] = {name: asdict(tier) for name, tier in TIERS.items()}
    text = json.dumps(spec, indent=1) + "\n"
    if args.check:
        if not OUT.exists() or OUT.read_text(encoding="utf-8") != text:
            sys.exit("site/src/data/openapi.json does not match the API. Run scripts/export_openapi.py")
        return
    OUT.write_text(text, encoding="utf-8")
    print(f"wrote {OUT.relative_to(ROOT)}: {len(spec['paths'])} paths")


if __name__ == "__main__":
    main()
