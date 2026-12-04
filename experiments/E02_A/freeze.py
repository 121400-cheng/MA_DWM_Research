"""Freeze earlier studies and record source and execution identity."""

import hashlib
import importlib
import json
from pathlib import Path
import platform
import subprocess
import sys

import torch


ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
EXPERIMENTS = ROOT / "experiments"


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def tree():
    yield ROOT / "README.md"
    yield ROOT / "run_e00.py"
    yield ROOT / "run_e01.py"
    for dir_name in ("experiments/E00", "experiments/E01", "checkpoints", "configs",
                     "source_audit", "adapters", "evaluation", "models", "tests"):
        yield from sorted(p for p in (ROOT / dir_name).rglob("*")
                          if p.is_file() and "__pycache__" not in p.parts)
    for report in sorted((ROOT / "reports").glob("*")):
        if report.name.startswith(("E00_", "E01_", "DreamerV3_")):
            yield report


def git_state(path):
    def git(*args):
        return subprocess.check_output(
            ["git", "--no-optional-locks", "-c", f"safe.directory={path}", "-C", str(path), *args], text=True,
        ).rstrip()
    if not (path / ".git").exists():
        return {"path": str(path), "git": "no .git metadata"}
    return {"path": str(path), "head": git("rev-parse", "HEAD"),
            "branch": git("branch", "--show-current"), "status": git("status", "--short", "--branch", "-uall")}


def verify():
    frozen = json.loads((HERE / "freeze_manifest.json").read_text())
    current = {str(p.relative_to(ROOT)): digest(p) for p in tree()}
    if current != frozen["e00_e01_files"]:
        changed = sorted(p for p in set(current) | set(frozen["e00_e01_files"])
                         if current.get(p) != frozen["e00_e01_files"].get(p))
        raise RuntimeError(f"Frozen E00/E01 artifacts changed: {changed}")
    origin = json.loads((ROOT / "source_audit/provenance.json").read_text())
    for row in origin["mapping"]:
        if digest(Path(row["source"])) != frozen["source_files"][row["source"]]:
            raise RuntimeError(f"Source artifact changed during E02: {row['source']}")
    current_git = [git_state(Path(item["path"])) for item in frozen["git"]]
    if current_git != frozen["git"]:
        raise RuntimeError("A recorded Git state changed during E02")
    return {"frozen_artifacts_match": len(current), "source_artifacts_match": len(origin["mapping"]),
            "git_states_match": len(current_git)}


def main():
    if (HERE / "freeze_manifest.json").exists():
        result = verify()
        (HERE / "freeze_verified.json").write_text(json.dumps(result, indent=2))
        print(result)
        return
    origin = json.loads((ROOT / "source_audit/provenance.json").read_text())
    source = {row["source"]: digest(Path(row["source"])) for row in origin["mapping"]}
    expected = {row["source"]: row["sha256"] for row in origin["mapping"]}
    if source != expected:
        raise RuntimeError("Original baseline source files differ from E00 provenance")
    modules = {n: importlib.import_module(n) for n in ('torch', 'mujoco', 'mujoco_warp', 'warp', 'mjlab')}
    versions = {n: {'version': str(getattr(m, '__version__', 'see pinned source')), 'origin': str(m.__file__)} for n, m in modules.items()}
    entry = {"git": [git_state(Path(r["path"])) for r in origin["repos"].values()] + [git_state(ROOT)],
             "e00_e01_files": {str(p.relative_to(ROOT)): digest(p) for p in tree()},
             "source_files": source, "python": sys.version, "platform": platform.platform(),
             "versions": versions,
             "cuda": torch.version.cuda, "gpu": torch.cuda.get_device_name(0)}
    (HERE / "freeze_manifest.json").write_text(json.dumps(entry, indent=2))
    print("Frozen", len(entry["e00_e01_files"]), "E00/E01 artifacts and", len(source), "source artifacts")


if __name__ == "__main__":
    main()
