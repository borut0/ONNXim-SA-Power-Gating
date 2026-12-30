#!/usr/bin/env python3
"""Allowlisted, history-free public source snapshot. Default: inventory only."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess

ROOT = Path(__file__).resolve().parents[2]
PATTERNS = (
    "README.md", "LICENSE", "CITATION.cff", "THIRD_PARTY_NOTICES.md", ".gitignore", ".dockerignore",
    "requirements-*.txt", "CMakeLists.txt", "conanfile.txt",
    "docs/*.md", "scripts/release/*.py", "scripts/release/*.sh",
    "src/*.cc", "src/*.h", "src/CMakeLists.txt",
    "tests/*.cc", "tests/*.h", "tests/CMakeLists.txt",
    "configs/*.json", "configs/booksim2_configs/*.icnt",
    "configs/ramulator2_configs/*.yaml", "configs/ramulator_configs/*.cfg",
    "traces/input_32_8.csv",
    "power_model/summarize*.py", "power_model/event_driven_sa.py",
    "power_model/shared_sa_comparison.py", "power_model/regate_baseline.py",
    "power_model/reference_sa_energy.py", "power_model/calculate_regate_artifact_model.py",
    "power_model/tests/test_*.py",
    "power_model/workload_suite/build_component_selection_evidence.py",
    "power_model/workload_suite/model_lists/*.json",
    "models/language_models/*.json", "artifact/data/*.json",
    "artifact/data/README.md",
    "scripts/generate_cnn_onnx.py", "scripts/generate_transformer_onnx.py",
    "scripts/release/tests/test_*.py",
    "extern/ramulator_custom/LICENSE", "extern/ramulator_custom/PROVENANCE.md",
    "artifact/validation/resnet18_schema4/*.json", "artifact/validation/resnet18_schema4/*.md",
    "docs/figures/*.png", "docs/figures/*.pdf", "docs/figures/*.json", "docs/figures/*.csv",
    "docs/figures/README.md",
)
DEPENDENCIES = ("booksim", "onnx", "protobuf", "ramulator2", "torch2timeloop")
DENY_PARTS = {".git", ".aws", ".codex", ".agents", "__pycache__", ".venv",
              ".paper_edit", ".github"}


def git(directory, *args):
    return subprocess.check_output(["git", "-C", str(directory), *args])


def tracked_sources(directory):
    for entry in git(directory, "ls-files", "--stage", "-z").split(b"\0"):
        if not entry:
            continue
        metadata, relative = entry.decode().split("\t", 1)
        mode = metadata.split()[0]
        path = directory / relative
        if mode == "160000":
            if not path.is_dir():
                raise ValueError(f"uninitialized nested dependency: {relative}")
            yield from tracked_sources(path)
        elif (path.is_file() and path.suffix not in (".bak", ".orig") and
              not DENY_PARTS.intersection(path.relative_to(ROOT).parts)):
            yield path


def inventory():
    files = set()
    for pattern in PATTERNS:
        # Path.glob is recursive only with **; source trees need ** for nested operations.
        candidates = ROOT.glob(pattern)
        files.update(p for p in candidates if p.is_file())
    for directory in ("src", "tests"):
        files.update(p for p in (ROOT / directory).rglob("*")
                     if p.is_file() and p.suffix in (".h", ".cc"))
    files.update((ROOT / "artifact/data/comparisons").glob("*/comparison.json"))
    files.update(tracked_sources(ROOT / "extern/ramulator_custom"))
    dependencies = {}
    for name in DEPENDENCIES:
        directory = ROOT / "extern" / name
        revision = git(directory, "rev-parse", "HEAD").decode().strip()
        dependencies[name] = {
            "revision": revision,
            "tracked_worktree_modified": bool(git(directory, "diff", "HEAD", "--")),
            "source": "tracked working-tree snapshot; untracked files excluded"
        }
        files.update(tracked_sources(directory))
    for path in files:
        if path.is_symlink() or DENY_PARTS.intersection(path.relative_to(ROOT).parts):
            raise ValueError(f"unsafe export path: {path.relative_to(ROOT)}")
        # Public upstream ONNX conformance fixtures are not research model weights.
        upstream_fixture = path.suffix.lower() == ".onnx" and path.is_relative_to(ROOT / "extern/onnx")
        if path.suffix.lower() in (".onnx", ".pt", ".pth", ".lib", ".db", ".vcd", ".raw", ".pem", ".key") and not upstream_fixture:
            raise ValueError(f"requires explicit redistribution review: {path.relative_to(ROOT)}")
    return sorted(files), dependencies


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, help="new output directory; omit to inventory")
    args = p.parse_args()
    files, dependencies = inventory()
    hashes = {str(path.relative_to(ROOT)): hashlib.sha256(path.read_bytes()).hexdigest()
              for path in files}
    print(json.dumps({"file_count": len(files), "bytes": sum(p.stat().st_size for p in files),
                      "dependencies": dependencies}, indent=2))
    if args.output is None:
        return
    destination = args.output.resolve()
    if destination == ROOT or (ROOT in destination.parents and
                               not destination.is_relative_to(ROOT / "artifacts")):
        raise ValueError("export outside the checkout or under its artifacts/ directory")
    destination.mkdir(parents=True, exist_ok=False)
    for path in files:
        relative = path.relative_to(ROOT)
        target = destination / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, target)
    (destination / "DEPENDENCIES.json").write_text(json.dumps(dependencies, indent=2) + "\n")
    (destination / "MANIFEST.sha256.json").write_text(json.dumps(hashes, indent=2) + "\n")
    print("Exported source snapshot only; no Git repository initialized or pushed.")


if __name__ == "__main__":
    main()
