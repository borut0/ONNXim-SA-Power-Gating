# Installation

Analysis: Python 3.10+ for standard-library checks; Python 3.10/3.11 is recommended
for the pinned plotting packages. Install requirements-analysis.txt in a venv.
Pins describe a target environment, not a claim of a newly provisioned build.

Simulator: Linux, GCC/G++ 10+ with C++20 support, Make, CMake 3.22.1, Conan 1.57.
The historical environment used Ubuntu 20.04/GCC 10. Conan 2 is incompatible
with the current conanbuildinfo.cmake integration. Use Python 3.10 for Conan 1.

    python3.10 -m venv .venv-build
    . .venv-build/bin/activate
    python -m pip install -r requirements-build.txt
    bash scripts/release/build.sh
    ctest --test-dir build --output-on-failure

The build script refuses an existing CMake cache and uses the required in-tree
build/ path, hard-coded by upstream CMake. Move any old build aside yourself.
Network access to Conan and GoogleTest download servers is required on a fresh
machine. Clean compilation is a remaining release gate.

The curated export vendors initialized dependency sources. In a development
checkout only, git submodule update --init --recursive can restore missing
dependencies, but cannot restore uncommitted instrumentation. Never reset dirty
submodules to initialize a release.

Model binaries are not bundled. Optional model export dependencies are listed
in requirements-models.txt; upstream instructions are preserved separately.
The CNN exporter initializes random weights for structural simulation, not
inference-accuracy evaluation. New exports must be operator-audited and hashed.

The inherited Dockerfile is historical (unpinned packages and Git dependency).
It is not a certified clean-release recipe. No release tool starts containers.
Do not publish a research image containing private models or licensed technology.
Build a fresh image from the curated export only after native build validation.
