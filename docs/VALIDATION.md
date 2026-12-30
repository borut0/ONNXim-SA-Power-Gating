# Preparation validation record

Preparation date: 2026-12-29. No simulation, container start, commit or push.

| Check | Result |
| --- | --- |
| Python power-model tests on host | 106 passed |
| New compact-evidence tests | 4 passed |
| Same 110 tests in isolated history-free export | Passed |
| Archived comparisons from stopped happy_noether | 15 imported byte-exactly, checksummed |
| ON/DS/OFF partitions, saving arithmetic, additive ablation | Passed |
| Rounded bank-saving headlines | 93.3% GreenSA; 20.4% adapted ReGate |
| Selected five host/container source/config hashes | Matched |
| Host versus container simulator binary hashes | Different |
| Build script syntax and preflight | Checked; no simulation started |
| Fresh Conan/CMake/C++ build | Not run; host Conan unavailable |
| Historical C++ test executables | Not used to validate newer source |
| New figure generation | Tested with existing plotting venv, not a fresh pinned install |
| Pinned build/model/analysis dependency installation | Not provisioned from scratch |

The host default Python lacks matplotlib. Plot checks use the existing
.venv-plot environment (matplotlib 3.11.1, NumPy 2.5.3). The Python 3.10/3.11
requirements files specify a separate target environment, not that local venv.

Raw trace reconstruction, exact revised-paper runtime, whole-tree Docker
equivalence, and matched silicon leakage/timing/area are not certified by these
checks. See RELEASE_STATUS.md rather than interpreting arithmetic tests as
full experimental validation.

## Subsequent no-lockout change

Removed the forced minimum-OFF stall in schema 4. Seven new tests cover short
gaps, zero lockout counters, rejected extra stalls, equal PE-wake-only replay
cost, revision separation, and retained transition energy. All 113 accounting
tests and 4 release tests pass. Existing legacy-policy tests remain in place.
The C++ timing test now expects GreenSA's second separated wave at cycle 13,
like ReGate, instead of cycle 59. It has NOT been compiled/run here: the build
cache was copied from /workspace/ONNXim and references unavailable build tools.
No new simulation or performance figure was generated. Historical evidence and
the earlier Docker hash comparison describe the pre-change snapshot.

## Subsequent Docker ResNet-18 validation

The user authorized starting happy_noether and running the updated model.
Simulator and Simulator_test rebuilt successfully there. All 113 accounting
tests and 16 selected C++ policy/metadata tests passed. All 169 checked source,
test and configuration files matched the host after synchronization.

Three policy simulations and one independent idleness run completed with exit 0;
matched SA work, state partitions and idleness validation passed. Every new
trace is schema 4 and reports zero lockout cycles/events.
Results, input/binary hashes and the test log are saved locally under
artifacts/resnet18_schema4_validation/. Redistributable compact results and
comparison reports are also included in artifact/validation/resnet18_schema4/.
Historical result records
and paper files remain unchanged; this verifies only ResNet-18.
