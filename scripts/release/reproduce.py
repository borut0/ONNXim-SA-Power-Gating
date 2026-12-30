#!/usr/bin/env python3
"""Validate compact comparison evidence and reproduce bank plots, without simulation."""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import statistics

ROOT = Path(__file__).resolve().parents[2]


def read_rows(directory):
    rows = []
    for path in sorted(directory.glob("*/comparison.json")):
        data = json.loads(path.read_text())
        if data.get("matched_sa_work_validation_pass") is not True:
            raise ValueError(f"work matching failed: {path}")
        runs = data["runs_at_representative_beta_0_1"]
        green = runs["ours"]["our_weight_bank_cycles"]
        regate = runs["regate"]["regate_weight_bank_cycles"]
        for bank in (green, regate):
            if bank["capacity"] <= 0 or any(
                not isinstance(v, (int, float)) or not math.isfinite(v) or v < 0
                for v in bank.values()
            ):
                raise ValueError(f"invalid counters: {path}")
            if sum(v for k, v in bank.items() if k != "capacity") != bank["capacity"]:
                raise ValueError(f"nonpartitioned bank capacity: {path}")
        capacity = green["capacity"]
        on, ds, off = (100 * green[k] / capacity for k in ("on", "ds", "off"))
        # Ablation uses the ReGate accounting on the SAME GreenSA trace.
        mapped = runs["ours"]["regate_weight_bank_cycles"]
        mapped_on = mapped["on"] + mapped["w_on"]
        if mapped["capacity"] != capacity or mapped_on < green["on"] + green["ds"]:
            raise ValueError(f"invalid same-trace ablation partition: {path}")
        mapping = 100 * (1 - mapped_on / capacity)
        retention = 0.58 * ds
        final_off = 100 * (mapped_on - green["on"] - green["ds"]) / capacity
        saving = 100 - on - 0.42 * ds
        if not math.isclose(mapping + retention + final_off, saving, abs_tol=1e-8):
            raise ValueError(f"ablation does not reconstruct saving: {path}")
        rows.append(dict(workload=path.parent.name, on=on, ds=ds, off=off,
                         greensa=saving, regate=100 * regate["off"] / regate["capacity"],
                         mapping=mapping, retention=retention, final_off=final_off,
                         sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
    if not rows:
        raise ValueError(f"no comparison records in {directory}")
    return rows


def plots(rows, output):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    names = {"wide_resnet50_2": "WRN-50-2", "opt_125m_single": "OPT-125M",
             "llama3_8b": "Llama-3-8B", "gpt2": "GPT-2", "alexnet": "AlexNet",
             "opt_1_3b": "OPT-1.3B", "opt_2_7b": "OPT-2.7B", "opt_6_7b": "OPT-6.7B",
             "resnet18": "ResNet-18", "resnet34": "ResNet-34", "resnet50": "ResNet-50",
             "resnet101": "ResNet-101", "vgg11": "VGG-11", "vgg16": "VGG-16",
             "vgg19": "VGG-19", "average": "Average"}
    rows = list(rows) + [dict(workload="average", **{
        key: statistics.mean(row[key] for row in rows)
        for key in ("on", "ds", "off", "greensa", "regate", "mapping", "retention", "final_off")})]
    labels = [names.get(r["workload"], r["workload"].replace("_", "-")) for r in rows]
    x = np.arange(len(rows))
    plt.rcParams.update({"font.size": 8, "pdf.fonttype": 42})
    for kind in ("bank_states", "bank_saving", "ablation"):
        fig, ax = plt.subplots(figsize=(7, 3.3))
        style = dict(edgecolor="black", linewidth=0.5)
        if kind == "bank_saving":
            ax.bar(x - .18, [r["regate"] for r in rows], .36,
                   label="ReGate (adapted)", color="#315F8C", hatch="//", **style)
            ax.bar(x + .18, [r["greensa"] for r in rows], .36,
                   label="GreenSA", color="#D99225", **style)
            ax.set_ylabel("Weight-bank static-energy\nsaving (%)")
        else:
            keys = ("on", "ds", "off") if kind == "bank_states" else ("mapping", "retention", "final_off")
            legends = ("ON", "Deep Sleep", "OFF") if kind == "bank_states" else ("Mapping", "Deep Sleep", "Final-use OFF")
            bottom = np.zeros(len(rows))
            for key, label, color, hatch in zip(keys, legends,
                    ("#315F8C", "#D99225", "#E9EDF2"), ("", "..", "//")):
                values = np.array([r[key] for r in rows])
                ax.bar(x, values, bottom=bottom, label=label, color=color, hatch=hatch, **style)
                bottom += values
            ax.set_ylabel("Time in each bank\npower state (%)" if kind == "bank_states"
                          else "Weight-bank static-energy\nsaving (%)")
        ax.set_ylim(0, 105)
        ax.set_xticks(x, labels, rotation=60, ha="right")
        ax.legend(ncol=3, frameon=False, fontsize=7)
        fig.tight_layout()
        fig.savefig(output / f"{kind}.pdf", bbox_inches="tight")
        fig.savefig(output / f"{kind}.png", dpi=200, bbox_inches="tight",
                    metadata={"Software": "GreenSA result reproduction"})
        plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT / "artifact/data/comparisons")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--plots", action="store_true")
    args = parser.parse_args()
    rows = read_rows(args.data)
    if args.plots:
        try:
            import matplotlib
            import numpy
        except ImportError as error:
            raise SystemExit("Plotting needs requirements-analysis.txt; use a plotting venv.") from error
    args.output.mkdir(parents=True, exist_ok=False)
    numeric = ("on", "ds", "off", "greensa", "regate", "mapping", "retention", "final_off")
    result = {"scope": "archived comparison arithmetic; not a new simulation",
              "workload_count": len(rows), "ds_ratio": 0.42,
              "mean": {k: statistics.mean(r[k] for r in rows) for k in numeric},
              "workloads": rows}
    (args.output / "summary.json").write_text(json.dumps(result, indent=2) + "\n")
    with (args.output / "results.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    if args.plots:
        plots(rows, args.output)
    print(json.dumps({k: v for k, v in result.items() if k != "workloads"}, indent=2))


if __name__ == "__main__":
    main()
