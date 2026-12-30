# Reproduction levels

1. Run Python tests: python3 -m unittest discover -s power_model/tests -v.
2. Reproduce compact evidence: python3 scripts/release/reproduce.py --output artifacts/reproduced.
3. Add --plots after installing requirements-analysis.txt to regenerate charts.
4. Build current source, supply models, preflight run_policies.py, then add --run
   to explicitly start three sequential matched-policy simulations.
5. Exact revised-paper reproduction remains uncertified: recover original logs,
   model hashes, build provenance, and fresh validation of the no-lockout revision.

Compact comparisons were recovered read-only from stopped happy_noether.
These are archived results, not newly simulated evidence. OPT-66B is absent.
Never substitute another model's numbers. The scripts report input SHA-256 hashes.

Ablation is fixed-trace energy decomposition: mapping-only, retention with dead
tails ON, final-use OFF with reusable gaps ON, and both. It does not measure
counterfactual schedules or ablation runtime. Independent ReGate horizons can
differ slightly from mapping-only decomposition on GreenSA's trace.

For language-model preflight:

    python3 scripts/release/run_policies.py --model-list power_model/workload_suite/model_lists/opt_125m_12l_single_32_8.json --mode language --trace input_32_8.csv --output artifacts/opt125m

Review the manifest, then add --run. run_single_layer=true in a dimensional model
description means representative decoder execution, not full-model latency.
ONNX graph binaries require independent operator auditing.

Fresh runs clear inherited ONNXSIM_* profiler variables and record commands,
input hashes, logs and exit codes. They use schema 4 with no forced minimum-OFF
interval. Archived schema-2/3 comparisons are historical lockout-policy results,
not outputs of this revision. Large-model simulations can take substantial time
and disk; they are not installation smoke tests.
