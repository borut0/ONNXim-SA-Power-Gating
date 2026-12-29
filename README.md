# GreenSA

Research artifact for **GreenSA: Static Power Management for NPU Systolic Arrays**,
prepared for PDP 2027. Acceptance and publication metadata are pending verification.

GreenSA extends [ONNXim](https://github.com/PSAL-POSTECH/ONNXim) with independent
control of PE computation and PE-local weight banks. Its contribution is
mapping- and generation-lifetime-aware bank management, including Deep Sleep
retention, final-use OFF, and safe bank reuse after the last wave drains.
Activation-wave PE gating builds on ReGate.

## Architecture

```text
preload + mapping -> generation / consumer tracking -> independent W0/W1 states
activation wave -> PE control + selected-bank wake
W0 / W1 -> bank mux -> MAC -> partial sum
```

The study configuration has four 128 × 128 weight-stationary arrays, two-byte
operands, BookSim2, and Ramulator2 HBM2 with 128 GiB configured capacity.
Two bytes specify width, not validated FP16 numerical semantics.

## Results and scope

The paper reports **93.3% average weight-bank leakage-energy saving** for GreenSA,
versus **20.4%** for the adapted ReGate baseline, over 15 workload configurations.
These are weight-bank results, not measured whole-NPU energy. Deep Sleep leakage
is set to 0.42 of ON leakage; OFF leakage is set to zero.

The evaluated ReGate adaptation substitutes mapped-footprint gating for numerical
zero detection, which ONNXim does not model. See [methodology](docs/METHODOLOGY.md)
and [release status](docs/RELEASE_STATUS.md) before interpreting results.

The current schema-4 `ours` policy does not force a minimum-OFF interval.
Archived comparison records predate this change and are not new-policy results.
Exact revised-paper reproduction, measured end-to-end penalty, and complete
physical area/power overhead remain uncertified.

A fresh Docker ResNet-18 validation passed 113 accounting tests and 16 selected
C++ tests. Idleness and bank saving agree closely with the archived results.
Its full-simulator runtime increases are 0.04449% ReGate and 0.11674% GreenSA;
the equal PE-wake-only replay estimate is a different metric. See the
[validation report](artifact/validation/resnet18_schema4/paper_consistency.md).

## Quick start

Python 3.10+; standard-library validation needs no pip packages:

```sh
python3 -m unittest discover -s power_model/tests -v
python3 scripts/release/reproduce.py --output artifacts/reproduced
```

To regenerate plots, use Python 3.10/3.11:

```sh
python3 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements-analysis.txt
python scripts/release/reproduce.py --output artifacts/reproduced-plots --plots
```

These checks use archived compact evidence; they do not rerun inference.
For source builds see [installation](docs/INSTALL.md). For a new experiment:

```sh
python3 scripts/release/run_policies.py --model-list power_model/workload_suite/model_lists/resnet18_1.json --output artifacts/resnet18
```

This is preflight only. Supply the model, build current source, and add `--run`
to explicitly launch the three policy simulations. See [reproduction](docs/REPRODUCIBILITY.md).

## Repository guide

| Path | Purpose |
| --- | --- |
| `src/`, `tests/` | Simulator and C++ validation |
| `configs/`, `traces/` | Architecture and request inputs |
| `power_model/` | Accounting, analysis, Python tests; historical modes remain separate |
| `artifact/data/`, `artifact/validation/` | Archived comparisons and current validation |
| `scripts/release/` | Safe export, build, run, reproduction |
| `docs/` | Methodology, installation, limitations, release checklist |

## Limitations

Architectural modeling does not establish numerical accuracy or circuit signoff.
Bank-state savings omit uncharacterized transition/control/switch energy.
Retention/wake parameters are inputs, not matched-node measurements.
Representative-layer OPT/Llama runs are not full-model latency measurements.
Raw traces and model binaries are not bundled. Cross-workload averages give each
workload equal weight. See [remaining release gates](docs/RELEASE_STATUS.md).

## Attribution and citation

The upstream ONNXim MIT [LICENSE](LICENSE) is unchanged. Its original README is
preserved in [docs/UPSTREAM_ONNXIM.md](docs/UPSTREAM_ONNXIM.md).
Dependencies retain their own licenses; see [notices](THIRD_PARTY_NOTICES.md).

Cite this software using [CITATION.cff](CITATION.cff), and cite
[ONNXim](https://doi.org/10.1109/LCA.2024.3484648) when using the simulator.
Credit ReGate and Slumber for inherited mechanisms and parameter provenance.
Until publication details are confirmed:

```bibtex
@misc{greensa_artifact,
  author = {Fenil Niteshbhai Shah and Devashree Tripathy and Aryabartta Sahu},
  title = {GreenSA: Static Power Management for NPU Systolic Arrays},
  howpublished = {Research software artifact; PDP 2027 submission}
}
```

Report the artifact revision, policy/schema, config, model scope, trace, and
parameters with new results. Do not attach private weights or technology files
to issues. The preparation scripts never publish automatically.
