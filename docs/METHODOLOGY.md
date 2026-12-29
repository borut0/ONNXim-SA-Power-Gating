# Architecture and metrics

The study configuration is configs/systolic_ws_128x128_c4_booksim2_big_model.json:
four 1 GHz cores, each with one 128 x 128 weight-stationary array, 32 MiB main
and 4 MiB accumulator scratchpads; two-byte operands; BookSim2 at 1 GHz with
16 injection ports/core; Ramulator2 HBM2 at 1.2 GHz, 16 channels, 128 GiB capacity.
Operand width does not establish FP16 numerical execution.

ONNXSIM_SHARED_SA_POLICY selects always_on, regate, or ours. Schema-4
SHARED_SA_TIMING events associate preloads and consumers with bank generations.
Logical final-consumer accounting is distinct from physical wave completion;
a bank cannot be overwritten while its last wave still needs its weight.
Current schema-4 code adds leading PE and OFF-bank preload wake cycles without
enforcing a minimum separated-wave interval. Short OFF episodes still incur
the unchanged PE transition-energy charge. Schema-2/3 logs retain their historical
48-cycle lockout semantics; the validator distinguishes these revisions.

The adapted ReGate baseline uses the same dual-bank organization. Numerical
zero-weight detection is absent. The comparator supports delayed/optimistic
mapped masks; report which is used. Do not call it an exact original-ReGate run.

Bank-cycles ON + DS + OFF = capacity across both banks, every PE and every core.
With leakage ratios 1/0.42/0, saving (%) = 100 * [1 - (ON + 0.42*DS)/capacity].
Four 128 x 128 arrays have 131,072 bank slots per common cycle. The comparator
pads to the run horizon while checking event bounds against each core endpoint.
Cross-workload means weight workloads equally, not by duration.

SA idle measures inactive core cycles; PE idle measures capacity without useful
MAC work. Neither is bank OFF time. Event intervals can be integrated without
dumping every cycle. State savings omit uncharacterized weight transition and
added circuitry energy. Beta is an assumed collective bank share of SA ON leakage,
not a measured technology constant. Whole-SA/NPU results are sensitivity projections.

Independent-run horizon changes include contention/scheduling changes.
fixed_sa_order_serial_scenario is serialized SA replay, not causal end-to-end
replay. Do not relabel it as measured full-workload penalty, or clamp a negative
observed change to zero and call it isolated policy overhead.
