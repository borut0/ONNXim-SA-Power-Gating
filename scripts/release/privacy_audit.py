#!/usr/bin/env python3
"""Read-only scan of every selected public file; prints locations, never secrets."""
import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location("release_export", Path(__file__).with_name("export.py"))
export = importlib.util.module_from_spec(spec)
spec.loader.exec_module(export)
PATTERNS = {
    "private_key": re.compile(rb"-----BEGIN (?:RSA |EC |OPENSSH |DSA )?PRIVATE KEY-----"),
    "github_token": re.compile(rb"\bgh[pousr]_[A-Za-z0-9]{36,255}\b"),
    "github_pat": re.compile(rb"\bgithub_pat_[A-Za-z0-9_]{50,255}\b"),
    "aws_access_id": re.compile(rb"\bAKIA[A-Z0-9]{16}\b"),
    "slack_token": re.compile(rb"\bxox[baprs]-[A-Za-z0-9-]{20,}\b"),
    "api_key": re.compile(rb"\bsk-(?:proj-|svcacct-)?[A-Za-z0-9_-]{40,}\b"),
    "home_directory": re.compile(rb"/home/" + rb"fenil(?:/|\b)|/" + rb"Users/[^/\s]+/"),
}
PUBLIC_EXAMPLES = {
    ("extern/protobuf/third_party/googletest/googletest/docs/XcodeGuide.md",
     "home_directory"): "Upstream documentation uses a generic username placeholder, not a researcher home."
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    files, dependencies = export.inventory()
    findings, records, public_examples = [], [], []
    for path in files:
        data = path.read_bytes()
        relative = str(path.relative_to(ROOT))
        records.append({"path": relative, "bytes": len(data),
                        "sha256": hashlib.sha256(data).hexdigest()})
        for label, pattern in PATTERNS.items():
            for match in pattern.finditer(data):
                finding = {"path": relative, "rule": label,
                           "line": data[:match.start()].count(b"\n") + 1}
                if (relative, label) in PUBLIC_EXAMPLES:
                    finding["reason"] = PUBLIC_EXAMPLES[(relative, label)]
                    public_examples.append(finding)
                else:
                    findings.append(finding)
    report = {
        "scope": "every file selected by the public exporter; no Git history",
        "limitations": "Pattern scan is not proof of absence of all secrets or a legal clearance.",
        "file_count": len(records), "bytes": sum(r["bytes"] for r in records),
        "findings": findings, "public_example_matches": public_examples,
        "dependencies": dependencies, "files": records,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if args.output.exists():
        raise ValueError("refusing to overwrite an audit report")
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({k: v for k, v in report.items() if k not in ("files", "dependencies")}, indent=2))
    if findings:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
