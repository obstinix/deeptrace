from __future__ import annotations

import json
import re
from pathlib import Path

ROOT = Path(__file__).parents[1]
README = (ROOT / "README.md").read_text(encoding="utf-8")


def versions() -> dict[str, str]:
    found = {}
    for name in ("requirements.txt", "requirements-deploy.txt", "requirements-dev.txt"):
        for package, version in re.findall(r"(?m)^([\w-]+)==([\w.]+)", (ROOT / name).read_text(encoding="utf-8")):
            found[package] = version
    lock = json.loads((ROOT / "site" / "package-lock.json").read_text(encoding="utf-8"))["packages"]
    wanted = json.loads((ROOT / "site" / "package.json").read_text(encoding="utf-8"))
    for package in {**wanted["dependencies"], **wanted["devDependencies"]}:
        if not package.startswith("@types/"):
            found[package] = lock[f"node_modules/{package}"]["version"]
    return found


def test_the_technology_tables_list_every_package_with_its_version():
    section = README.split("## Technology")[1].split("## Install and run")[0]
    listed = dict(re.findall(r"(?m)^\| (@?[\w/-]+) \| ([\d.]+) \|", section))
    assert listed == versions()


def test_badges_show_the_versions_in_use():
    found = versions()
    for badge, package in (("PyTorch", "torch"), ("FastAPI", "fastapi"), ("Astro", "astro"), ("React", "react"), ("TypeScript", "typescript"), ("ONNX_Runtime_Web", "onnxruntime-web")):
        assert f"/badge/{badge}-{found[package]}-" in README, badge


def test_every_file_and_heading_that_the_readme_links_to_exists():
    headings = {re.sub(r"[^\w -]", "", h.lower()).strip().replace(" ", "-") for h in re.findall(r"(?m)^#+ (.+)$", README)}
    for target in re.findall(r"(?:\]\(|src=\"|href=\")([^)\"]+)", README):
        if target.startswith("#"):
            assert target[1:] in headings, target
        elif not target.startswith("http"):
            assert (ROOT / target).exists(), target


def test_references_are_numbered_and_used():
    body, references = README.split("## References")
    numbers = [int(n) for n in re.findall(r"(?m)^(\d+)\. .*\]\(http", references)]
    assert numbers == list(range(1, len(numbers) + 1))
    assert {int(n) for n in re.findall(r"(?<=[\w)] )\[(\d+)\](?!\()", body)} == set(numbers)


def test_folders_in_the_tree_exist():
    tree = README.split("```text")[1].split("```")[0]
    for folder in re.findall(r"\[([\w.]+)\]", tree):
        assert (ROOT / folder).is_dir(), folder
