#!/usr/bin/env python3
"""Render supplied paper figures for the README without restyling their contents."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import shutil
import subprocess

from reproduce import read_rows

ROOT = Path(__file__).resolve().parents[2]
# Diagram PDFs can contain editor metadata, so publish only their PNG previews.
# Result PDFs are original vector plots, not regenerated approximations.
FIGURES = (
    ("GreenSA_weight_bank_control.pdf", "bank_control", False),
    ("circuit_block_diagram.pdf", "pe_architecture", False),
    ("matmul.pdf", "activation_wave", False),
    ("new_fsm.pdf", "power_states", False),
    ("05_idleness_results.pdf", "idleness", True),
    ("temporary_completed_bank_static_saving.pdf", "bank_saving", True),
    ("temporary_completed_bank_residency.pdf", "bank_states", True),
    ("greensa_ablation_stacked.pdf", "ablation", True),
)


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True,
                        help="new output directory; existing directories are not overwritten")
    parser.add_argument("--paper-figures", type=Path, required=True,
                        help="figure directory of the supplied paper project")
    parser.add_argument("--idleness-csv", type=Path,
                        default=ROOT / "docs/figures/idleness_15.csv")
    args = parser.parse_args()
    if not shutil.which("pdftoppm"):
        raise RuntimeError("pdftoppm is required to render the supplied figure PDFs")
    for source, _, _ in FIGURES:
        if not (args.paper_figures / source).is_file():
            raise FileNotFoundError(f"missing supplied figure: {source}")
    with args.idleness_csv.open() as stream:
        data = [row for row in csv.DictReader(stream) if row["workload"] != "Average"]
    if len(data) != 15 or len({row["workload"] for row in data}) != 15:
        raise ValueError("expected 15 distinct paper idleness workloads")
    rows = read_rows(ROOT / "artifact/data/comparisons")
    args.output.mkdir(parents=True, exist_ok=False)
    figures = {}
    for source, target, vector in FIGURES:
        path = args.paper_figures / source
        subprocess.run(["pdftoppm", "-f", "1", "-singlefile", "-scale-to", "2200",
                        "-png", str(path), str(args.output / target)], check=True)
        files = {target + ".png": sha256(args.output / (target + ".png"))}
        if vector:
            destination = args.output / (target + ".pdf")
            shutil.copyfile(path, destination)
            files[destination.name] = sha256(destination)
        figures[target] = {"source": source, "source_sha256": sha256(path),
                           "outputs_sha256": files}
    columns = ("workload", "sa_idle_percent", "pe_compute_idle_percent")
    with (args.output / "idleness_15.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(data)
    metadata = {
        "scope": "Direct renders of supplied GreenSA paper figures; no new simulation",
        "rendering": "pdftoppm, first page, PNG, longest side 2200 pixels; no restyling",
        "figures": figures,
        "idleness_csv_sha256": sha256(args.output / "idleness_15.csv"),
        "workload_count": len(rows),
        "bank_mean_saving_percent": {key: sum(row[key] for row in rows) / len(rows)
                                    for key in ("greensa", "regate")},
    }
    (args.output / "provenance.json").write_text(json.dumps(metadata, indent=2) + "\n")


if __name__ == "__main__":
    main()
