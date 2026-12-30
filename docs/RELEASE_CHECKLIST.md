# Maintainer release checklist

Before any public upload:

- [ ] Resolve every blocking item in RELEASE_STATUS.md.
- [ ] Confirm all authors approve the software release and citation metadata.
- [ ] Fresh-build and test the schema-4 no-lockout revision against the paper.
- [ ] Recover original model and raw-trace hashes; archive raw data separately
      if redistribution rights and storage allow it.
- [ ] Fresh-build and run C++ tests; do not rely on old binaries.
- [x] Restore original Ramulator MIT notice and document its ONNXim provenance.
- [ ] Scan the curated files for credentials/private details; review every
      allowlisted addition and dependency source. Automated exclusion is not a
      guarantee that embedded text contains no secrets.
- [ ] Confirm publication status, public repository URL, and DOI if available.

Prepare a candidate without touching Git history:

    python3 scripts/release/export.py
    python3 scripts/release/export.py --output artifacts/public-release-preview

The first command inventories files; the second requires a new directory.
The snapshot contains vendored tracked dependency sources, including local
modifications, DEPENDENCIES.json and a SHA-256 file manifest. It excludes .git,
models (except dimensional JSON descriptions), paper PDFs/drafts, and raw logs.
Owner-provided GreenSA diagram previews and result plots are included separately
under docs/figures/ with input provenance.
Upstream ONNX's publicly tracked conformance/example graphs remain with upstream
sources and are not the research workloads.

Inside the candidate, check:

    python3 -m unittest discover -s power_model/tests -v
    python3 -m unittest discover -s scripts/release/tests -v
    python3 scripts/release/reproduce.py --output artifacts/check

An exported candidate is not itself a Git working tree. Initialize/commit/push
only after explicit owner approval. Pushing the original development checkout
would expose historical tracked files despite .gitignore. Do not use git add .
in that checkout as a substitute for the export review.
