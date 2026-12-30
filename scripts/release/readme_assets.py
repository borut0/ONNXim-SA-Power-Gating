#!/usr/bin/env python3
"""Prepare README visuals from provided GreenSA diagrams and archived results."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import shutil
import subprocess

from reproduce import read_rows, plots

ROOT = Path(__file__).resolve().parents[2]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--diagram-source", type=Path)
    parser.add_argument("--paper", type=Path)
    parser.add_argument("--idleness-csv", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    inputs = {"idleness": hashlib.sha256(args.idleness_csv.read_bytes()).hexdigest()}
    if args.paper:
        inputs["camera_ready_pdf"] = hashlib.sha256(args.paper.read_bytes()).hexdigest()
    if args.diagram_source:
        if not shutil.which("pdftoppm"):
            raise RuntimeError("pdftoppm is required to render provided PDF diagrams")
        for source, target in (("GreenSA_weight_bank_control.pdf", "bank_control"),
                               ("circuit_block_diagram.pdf", "pe_architecture")):
            path = args.diagram_source / source
            inputs[source] = hashlib.sha256(path.read_bytes()).hexdigest()
            subprocess.run(["pdftoppm", "-f", "1", "-singlefile", "-scale-to", "1800",
                            "-png", str(path), str(args.output / target)], check=True)
    rows = read_rows(ROOT / "artifact/data/comparisons")
    plots(rows, args.output)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    with args.idleness_csv.open() as stream:
        data = [row for row in csv.DictReader(stream) if row["workload"] != "Average"]
    if len(data) != 15:
        raise ValueError("expected the paper's 15 idleness workloads")
    keys = ("sa_idle_percent", "pe_compute_idle_percent")
    average = dict(workload="Average", **{key: sum(float(row[key]) for row in data) / len(data)
                                        for key in keys})
    public_data = [{key: row[key] for key in ("workload",) + keys} for row in data]
    with (args.output / "idleness_15.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=("workload",) + keys)
        writer.writeheader()
        writer.writerows(public_data)
    data.append(average)
    x = np.arange(len(data))
    fig, ax = plt.subplots(figsize=(9, 3.6))
    for offset, key, label, color in (
            (-0.18, keys[0], "SA idle", "#7B959C"),
            (0.18, keys[1], "PE idle", "#D99225")):
        values = [float(row[key]) for row in data]
        ax.bar(x + offset, values, .36, label=label, color=color,
               edgecolor="black", linewidth=.5)
    labels = [str(row["workload"]).replace("Wide-ResNet-50-2", "WRN-50-2") for row in data]
    ax.set_xticks(x, labels, rotation=60, ha="right")
    ax.set_ylabel("Idleness (%)")
    ax.set_ylim(0, 105)
    ax.legend(ncol=2, frameon=False)
    fig.tight_layout()
    fig.savefig(args.output / "idleness.png", dpi=200, bbox_inches="tight")
    plt.close(fig)
    for pdf in args.output.glob("*.pdf"):
        # Keep vector result plots as optional downloadable scientific figures.
        inputs[pdf.name] = hashlib.sha256(pdf.read_bytes()).hexdigest()
    metadata = {
        "scope": "GreenSA README visuals; no new simulation",
        "paper": args.paper.name if args.paper else None,
        "inputs_sha256": inputs,
        "diagrams": "Rendered from author-provided GreenSA figure PDFs; no paper pages uploaded.",
        "results": "Rendered from archived paper-backing comparisons and the 15-workload idleness CSV.",
        "workload_count": len(rows),
        "bank_mean_saving_percent": {key: sum(row[key] for row in rows) / len(rows)
                                    for key in ("greensa", "regate")},
    }
    (args.output / "provenance.json").write_text(json.dumps(metadata, indent=2) + "\n")


if __name__ == "__main__":
    main()
