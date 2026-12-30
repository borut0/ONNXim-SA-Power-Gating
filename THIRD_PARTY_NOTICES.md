# Attribution and redistribution

GreenSA derives from PSAL-POSTECH ONNXim, copyright 2024 Parallel System
Architecture Lab at POSTECH, MIT licensed. The original LICENSE is unchanged;
the original README is preserved in docs/UPSTREAM_ONNXIM.md.

- ONNXim: https://github.com/PSAL-POSTECH/ONNXim;
  https://doi.org/10.1109/LCA.2024.3484648.
- ReGate: https://doi.org/10.1145/3725843.3756038, activation-wave PE control.
  The local mapped-footprint baseline is an adaptation, not the original artifact.
- Slumber: https://doi.org/10.1145/3370748.3406577, provenance of the assumed
  Deep Sleep leakage ratio, not a GreenSA circuit characterization.
- Gemmini: https://github.com/ucb-bar/gemmini, upstream mapping provenance.

ONNX, Protocol Buffers, BookSim2, Ramulator2 and torch2timeloop retain their
original license files. The public exporter vendors initialized tracked working
sources, including local BookSim2/Ramulator2 instrumentation. Dependency revisions
and dirty status are recorded in DEPENDENCIES.json in the export.
extern/ramulator_custom is inherited from ONNXim; retain its notices.
Do not assume every dependency is MIT because the top-level project is MIT.

BookSim2 carries redistribution notices in source-file headers, rather than a
standalone LICENSE in this checkout; preserve those headers. The legacy
ramulator_custom subtree now includes its restored original Ramulator MIT
notice and PROVENANCE.md identifying its ONNXim import and license source.

Do not distribute PDKs, commercial libraries/tools, SRAM compiler outputs,
third-party paper figures/PDFs, or pretrained weights without permission.
Full paper PDFs, drafts, reviews, and third-party paper figures are excluded.
The README includes owner-provided GreenSA diagrams and plots of the archived
GreenSA results; their input hashes are recorded in docs/figures/provenance.json.
Maintain source attribution and confirm applicable publication terms before
adding any publisher-formatted paper or externally owned artwork.
