#!/usr/bin/env python3
"""Import compact comparison JSONs from an explicit audit folder, never raw traces."""
import argparse
import hashlib
import json
from pathlib import Path

from reproduce import read_rows

ROOT = Path(__file__).resolve().parents[2]
MODELS = ("alexnet", "gpt2", "resnet18", "resnet34", "resnet50", "resnet101",
          "vgg11", "vgg16", "vgg19", "wide_resnet50_2", "opt_125m_single",
          "opt_1_3b", "opt_2_7b", "opt_6_7b", "llama3_8b")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", type=Path, required=True)
    p.add_argument("--output", type=Path, default=ROOT / "artifact/data")
    args = p.parse_args()
    inputs = {name: args.source / f"{name}.json" for name in MODELS}
    documents = {name: json.loads(path.read_text()) for name, path in inputs.items()}
    # Validate JSON before creating output; full arithmetic check follows import.
    for name, doc in documents.items():
        if doc.get("matched_sa_work_validation_pass") is not True:
            raise ValueError(f"unvalidated comparison: {name}")
    args.output.mkdir(parents=True, exist_ok=False)
    provenance = {
        "scope": "archived compact comparisons; original logs not bundled",
        "source": "stopped happy_noether:/workspace/ONNXim/power_model/final_experiments/booksim2_128gb",
        "opt_66b": "comparison unavailable; deliberately excluded",
        "ds_ratio": 0.42, "files": {},
        "targeted_host_container_matches": {
            "src/SystolicWS.cc": "c597a006853564b4bca8e02d726d06c7bcc1c30d126ea5feea19aef9340ba86a",
            "src/SystolicWS.h": "ac1002382607da3ef9e5a1fb7776c7c58a3943715b6db73906f4a137d0f5ba7b",
            "src/operations/Attention.cc": "b5afb44dd157979a90ef670a3e32eebc075d448830982e268067585bb54a2062",
            "power_model/shared_sa_comparison.py": "20d7db93e6722f7a16ab9d80d7e892bf8536c181c20f402ec8d895d0af71c724",
            "configs/systolic_ws_128x128_c4_booksim2_big_model.json": "00112af82c4f364d1b650deede53c35c670b1167f8134dab3a6c83b49e330b61"
        },
        "binary_sha256": {
            "host": "ea837f50166c60752b4dac392fcff1ff2e263d142fdb3da17532024f3d6ea117",
            "container": "770df3e0bab128a952e880917709a4930f8744b108995f03a71ecaa254af615d"
        }
    }
    for name, path in inputs.items():
        target = args.output / "comparisons" / name / "comparison.json"
        target.parent.mkdir(parents=True)
        # Preserve byte-exact records, allowing independent checksum verification.
        target.write_bytes(path.read_bytes())
        provenance["files"][str(target.relative_to(args.output))] = hashlib.sha256(target.read_bytes()).hexdigest()
    read_rows(args.output / "comparisons")
    (args.output / "provenance.json").write_text(json.dumps(provenance, indent=2) + "\n")
    print(f"Imported {len(inputs)} validated compact records; no simulation.")


if __name__ == "__main__":
    main()
