# GreenSA: Static Power Management for NPU Systolic Arrays

GreenSA is a reuse-aware power-management design for neural processing units.
It controls PE computation and locally stationary data independently: reusable
data enters Deep Sleep, data with no remaining use is turned OFF, and activation
waves wake the compute path and selected bank when needed.

This repository contains the ONNXim-based implementation, analysis tools,
paper-result data, diagrams, and reproduction instructions for the PDP 2027 work.

[Results](#results) · [Installation](docs/INSTALL.md) ·
[Reproduction](docs/REPRODUCIBILITY.md)

## Research idea

GreenSA combines three sources of information:

1. **Mapping** identifies required PE positions and leaves unmapped positions OFF.
2. **Generation lifetime** associates a preload with its later consumers, retaining
   reusable data and switching a bank OFF after its final use.
3. **Activation-wave control** coordinates PE computation and bank access. A bank
   cannot be overwritten until its final activation wave has drained.

<p align="center">
  <img src="docs/figures/bank_control.png" width="760" alt="Mapping and lifetime-aware bank control: retain reusable data in Deep Sleep or turn it OFF after final use">
</p>

*Mapping identifies the required footprint; future reuse determines Deep Sleep or OFF.*

## PE architecture

The evaluated weight-stationary PE has independently controlled local weight
banks and one shared compute path. A bank multiplexer supplies the selected
weight to the MAC. Activation-wave PE gating builds on ReGate; GreenSA adds
mapping- and lifetime-aware bank management.

<p align="center">
  <img src="docs/figures/pe_architecture.png" width="900" alt="GreenSA PE architecture showing independent weight-bank and compute-path power control">
</p>

<details>
<summary>Activation-wave operation and power-state transitions</summary>

<p align="center">
  <img src="docs/figures/activation_wave.png" width="1000" alt="PE computation and selected-weight-bank states as input data moves through the array">
</p>

The compute path and selected bank wake for computation. After use, a bank
enters Deep Sleep if another consumer remains, or OFF after its final use.

<p align="center">
  <img src="docs/figures/power_states.png" width="700" alt="Finite-state machines for the PE compute path and a weight bank">
</p>

</details>

## Results

The paper evaluates 15 CNN and Transformer workload configurations on four
128 × 128 weight-stationary arrays with 16-bit operands.

| Metric | Cross-workload average |
| --- | ---: |
| SA idleness | 67.2% |
| PE compute idleness | 91.1% |
| GreenSA weight-bank static-energy saving | **93.3%** |
| Adapted ReGate weight-bank static-energy saving | 20.4% |
| Additional contribution from Deep Sleep | 3.2 percentage points |

<p align="center">
  <img src="docs/figures/bank_saving.png" width="1000" alt="Weight-bank static-energy saving for GreenSA and the adapted ReGate baseline over 15 workloads">
</p>

Bank saving is relative to keeping both banks continuously ON. The accounting
uses normalized ON/Deep Sleep/OFF leakage of 1/0.42/0 and covers weight-bank
leakage, not measured whole-chip energy. The matched ReGate adaptation uses
mapped-footprint gating in place of numerical zero detection.

<p align="center">
  <img src="docs/figures/idleness.png" width="1000" alt="SA and PE compute idleness across the 15 evaluated workload configurations">
</p>

<details>
<summary>Weight-bank power states and mechanism contributions</summary>

<p align="center">
  <img src="docs/figures/bank_states.png" width="1000" alt="Fraction of bank cycles spent ON, in Deep Sleep, and OFF">
</p>

The banks spend 4.4% of their time ON, 5.4% in Deep Sleep, and 90.1% OFF on
average; displayed percentages are rounded.

<p align="center">
  <img src="docs/figures/ablation.png" width="1000" alt="Additive contributions of mapping, Deep Sleep, and final-use OFF to weight-bank static-energy saving">
</p>

The fixed-trace decomposition separates mapping, retention, and final-use OFF.
Final-use detection contributes most of the reduction.

</details>

The figures above are rendered directly from the supplied paper's figure PDFs,
with their layout, labels, and plotted values preserved. Source and output
checksums are recorded in [figure provenance](docs/figures/provenance.json).

## Quick start

The compact-result checks use Python 3.10+ and do not launch a simulation:

```sh
git clone https://github.com/borut0/ONNXim-SA-Power-Gating.git GreenSA
cd GreenSA

python3 -m unittest discover -s power_model/tests -v
python3 -m unittest discover -s scripts/release/tests -v
python3 scripts/release/reproduce.py --output artifacts/reproduced
```

To regenerate the result plots with Python 3.10/3.11:

```sh
python3 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements-analysis.txt
python scripts/release/reproduce.py --output artifacts/reproduced-plots --plots
```

For simulator builds and model preparation, follow [installation](docs/INSTALL.md).
Research model binaries are supplied separately. A preflight for a new experiment is:

```sh
python3 scripts/release/run_policies.py \
  --model-list power_model/workload_suite/model_lists/resnet18_1.json \
  --output artifacts/resnet18
```

After supplying the model and building the simulator, add `--run` to explicitly
start the three policy runs. OPT/Llama dimensional configurations with
`run_single_layer=true` represent decoder-layer experiments, not full-model latency.

## Repository guide

| Path | Contents |
| --- | --- |
| `src/`, `tests/` | Simulator implementation and C++ tests |
| `configs/`, `traces/` | Hardware configurations and request inputs |
| `power_model/` | State accounting, comparison tools, Python tests |
| `artifact/data/` | Archived comparisons and checksummed provenance |
| `docs/figures/` | README diagrams, plots, and figure provenance |
| `scripts/release/` | Reproduction, preflight, figure-rendering, and export tools |

## Attribution and citation

GreenSA extends [ONNXim](https://github.com/PSAL-POSTECH/ONNXim).
The upstream MIT [LICENSE](LICENSE), dependency notices, and original
[ONNXim README](docs/UPSTREAM_ONNXIM.md) are preserved.
See [third-party attribution](THIRD_PARTY_NOTICES.md) for ReGate, Slumber,
Gemmini, and the simulator dependencies.

Software citation metadata is in [CITATION.cff](CITATION.cff).
Report the artifact revision, policy/schema, configuration, model scope, request
trace, and power parameters with new results. Publication DOI metadata will be
added when verified. Do not attach private weights or technology files to issues.
