# ResNet-18 Docker validation

Rebuilt schema-4 simulator; no forced minimum-OFF interval.
113 Python accounting tests and 16 selected C++ policy/metadata tests passed.
All 169 checked host/Docker source, test and configuration files matched.

SA idle: 53.63652186%; PE compute idle: 94.01531113%.

| Bank static-energy saving | Archived paper backing | New | Difference (pp) |
| --- | ---: | ---: | ---: |
| regate weight-bank static-energy saving (%) | 66.73407839% | 66.73906817% | +0.00498979 |
| ours weight-bank static-energy saving (%) | 96.01255308% | 96.01591109% | +0.00335801 |

## Runtime (distinct from the fixed-order PE-wake estimate)

| Policy | Full-simulator cycles | Runtime increase vs always-on |
| --- | ---: | ---: |
| always_on | 471,985 | 0.00000000% |
| regate | 472,195 | 0.04449294% |
| ours | 472,536 | 0.11674100% |

## Interpretation

- SA/PE idleness matches the paper's ResNet-18 values at displayed precision.
- Bank saving changes by less than 0.005 percentage points for either policy.
- The fixed-order replay accounts PE wakes only; it does not include preload-bank wakes.
- Full-simulator runtime includes scheduling, memory and interconnect effects.
- Additional GreenSA OFF-to-ON preload wakes remain after removing the lockout.
- No paper figures, historical comparison records, or aggregate claims were changed.

PE-wake-only replay penalty: {"regate": 0.04830661991377383, "ours": 0.04830661991377383}.

Zero lockout cycles/events were reported. Preload wake events: 8 ReGate, 941 GreenSA; each has 621 leading PE wake cycles.
