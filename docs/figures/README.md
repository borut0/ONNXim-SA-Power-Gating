# README figures

These previews are rendered directly from the figure PDFs in the paper project
supplied by the project owner. They preserve the paper's layout, typography,
and plotted values rather than restyling the charts for the README.
No complete paper page, author-email block, or third-party NPU architecture
figure is included. Input and output hashes are in `provenance.json`.

- bank_control.png: author-provided mapping/lifetime diagram.
- pe_architecture.png: author-provided GreenSA PE block diagram.
- activation_wave.png: PE and selected-bank operation as input data propagates.
- power_states.png: PE compute-path and weight-bank state transitions.
- idleness.png: the paper's 15-workload SA/PE idleness values.
- bank_saving.png: archived matched-policy bank-saving comparisons.
- bank_states.png: ON/Deep Sleep/OFF bank-cycle fractions.
- ablation.png: fixed-trace mapping/retention/final-use decomposition.

The four result-chart PDFs are also included as vector downloads. The diagram
PDFs are not bundled; their PNG previews avoid carrying draw.io editor metadata.

Regenerate result charts:

    python3 scripts/release/reproduce.py --output artifacts/plots --plots

Render the supplied paper figures (requires Poppler's `pdftoppm`):

```sh
python3 scripts/release/readme_assets.py \
  --paper-figures path/to/paper/figures \
  --output artifacts/readme-figures
```

The source filenames are listed in `provenance.json`. The external paper project
is needed only to re-render these exact previews, not to run the analysis or
view the figures on GitHub. Numerical result reproduction uses the archived
comparison data and does not depend on the paper project.
