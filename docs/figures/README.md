# README figures

These are GreenSA visuals supplied or requested by the project owner.
No complete paper page, author-email block, or third-party NPU architecture
figure is included. Input hashes are in provenance.json.

- bank_control.png: author-provided mapping/lifetime diagram.
- pe_architecture.png: author-provided GreenSA PE block diagram.
- idleness.png: the paper's 15-workload SA/PE idleness values.
- bank_saving.png: archived matched-policy bank-saving comparisons.
- bank_states.png: ON/Deep Sleep/OFF bank-cycle fractions.
- ablation.png: fixed-trace mapping/retention/final-use decomposition.

Chart layout and labels are formatted for the README; underlying numerical
values are unchanged. The camera-ready input used to verify the paper title and
results is identified by filename and SHA-256, not bundled.

Regenerate result charts:

    python3 scripts/release/reproduce.py --output artifacts/plots --plots

Regenerate README charts using the compact idleness data:

    python3 scripts/release/readme_assets.py --output artifacts/readme-figures --idleness-csv docs/figures/idleness_15.csv

To also render the original diagrams, supply --diagram-source with the directory
containing GreenSA_weight_bank_control.pdf and circuit_block_diagram.pdf.
The original PDFs are not required to view the PNG previews on GitHub.
