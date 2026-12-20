#!/bin/bash

set -euxo pipefail

BASE_DIR=$PWD
BUILD_DIR=cmake-build-coverage-clang

export CC="clang-23"
export CXX="clang++-23"

export CXXFLAGS="-march=native -fprofile-instr-generate -fcoverage-mapping"
export CMAKE_BUILD_TYPE="Release"
export CMAKE_GENERATOR="Ninja"
export LLVM_PROFILE_FILE="$BUILD_DIR/raw/%p-%m.profraw"
export CMAKE_PREFIX_PATH="/opt/intel/oneapi/ipp/latest:/opt/intel/oneapi/mkl/latest"

rm -rf "$BUILD_DIR"
mkdir -p "$BUILD_DIR/raw"
mkdir "$BUILD_DIR/report"

cmake -S . -B "$BUILD_DIR" -D NEO_ENABLE_INTEL_IPP=ON -D NEO_ENABLE_INTEL_MKL=ON -D NEO_ENABLE_BENCHMARKS=OFF -D NEO_ENABLE_TOOLS=OFF -D NEO_ENABLE_PLUGIN=OFF
cmake --build "$BUILD_DIR" --target all
ctest --test-dir "$BUILD_DIR" --output-on-failure -j

grcov "$BUILD_DIR/raw" -s . \
  --llvm-path /usr/lib/llvm-23/bin \
  --binary-path "$BUILD_DIR/test/neo-tests" \
  --ignore "$BUILD_DIR/**" \
  --ignore "**/*_test.cpp" \
  -t html,lcov --branch --ignore-not-existing -o "$BUILD_DIR/report"
