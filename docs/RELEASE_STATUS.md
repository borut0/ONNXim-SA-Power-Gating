# Release status

Initial public-release candidate. Exact all-workload paper reproduction is not certified.

Verified:

- Host Python accounting tests: 106 passed.
- Stopped happy_noether contains 15 workload comparisons; OPT-66B is absent.
- Host/container hashes match for SystolicWS.cc, SystolicWS.h, Attention.cc,
  shared_sa_comparison.py, and the study config. This is a targeted check,
  not a full-tree match.
- Host/container simulator binaries differ; old host binaries predate code changes.
- BookSim2/Ramulator2 have local tracked modifications; gitlinks alone lose them.

Remaining gates:

- Rebuild and validate the new schema-4 no-lockout implementation. Historical
  schema-2/3 results remain unchanged and must not be relabeled as new-policy data.
- Establish performance-number provenance and distinguish fixed-order SA replay
  from end-to-end simulation. No validated performance headline is claimed here.
- Restore raw logs, exact model hashes, and a fresh clean source build.
- Characterize DS/wake/control/switch costs before physical overhead claims.
  Historical synthesis folders include other controllers; they are not proof
  of a synthesized final GreenSA design.
- Acceptance/publication and DOI metadata remain unverified. The owner has
  authorized publishing this initial software snapshot; do not label it an
  accepted proceedings artifact or invent publication metadata.
- Legacy extern/ramulator_custom provenance was traced to ONNXim's initial
  import; the original Ramulator MIT notice has been restored. BookSim2 notices
  remain in source headers. Retain these notices when redistributing.

Use scripts/release/export.py, an allowlisted source export without .git history.
Do not push this dirty development tree wholesale. .gitignore does not untrack
files or remove secrets from old commits.

The forced minimum-OFF interval has now been removed from source and trace replay.
The 47-cycle PE transition-energy parameter, one-cycle PE/preload wakes, bank
allocation/lifetime protection, and DS accounting are unchanged. Legacy trace
validation remains available; mixed-revision policy comparisons fail closed.
Python tests now total 117 (113 accounting tests plus 4 release-evidence tests).
The host build cache references /workspace/ONNXim and missing tools. Subsequently,
the valid Docker environment rebuilt Simulator and Simulator_test successfully;
113 Python tests and 16 selected C++ policy/metadata tests passed. A fresh build
from a newly provisioned public export is still not certified.

ResNet-18 was rerun in Docker for all three policies plus independent idleness.
See artifact/validation/resnet18_schema4/paper_consistency.md.
Idleness matches and bank savings differ by less than 0.005 percentage points.
Actual runtime increases are 0.04449294% ReGate and 0.11674100% GreenSA, whereas
the PE-wake-only fixed-order estimate is 0.04830662% for both. These quantities
must not be interchanged. No all-workload runtime claim follows from this check.

Excluded: reviews/drafts, attachments, slides, resumes, scratch directories, raw
logs, binaries/caches, models, proprietary technology and commercial tool files.
Full paper PDFs and third-party artwork are not exported. Owner-provided
GreenSA diagrams are rendered as PNG previews, and README result plots are
regenerated from the archived values with figure provenance recorded.
No data is deleted. No release tool adds, commits, pushes, starts Docker, or runs
simulation implicitly. Review exported dependency licenses and the file manifest.
