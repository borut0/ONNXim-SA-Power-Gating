#!/usr/bin/env bash
# Fresh build only. Never reuse or remove a user's existing CMake cache.
set -euo pipefail
cd "$(dirname "$0")/../.."
if [[ -f build/CMakeCache.txt ]]; then
  echo "Refusing existing build/CMakeCache.txt; move the old build aside first." >&2
  exit 1
fi
for path in extern/onnx/CMakeLists.txt extern/protobuf/cmake/CMakeLists.txt extern/booksim/CMakeLists.txt extern/ramulator2/CMakeLists.txt; do
  test -f "$path" || { echo "Missing dependency: $path" >&2; exit 1; }
done
command -v conan >/dev/null
conan --version | grep -q 'Conan version 1\.' || { echo "Conan 1.x required" >&2; exit 1; }
mkdir -p build
(cd build && conan install .. --build=missing)
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --target Simulator Simulator_test --parallel "${BUILD_JOBS:-2}"
