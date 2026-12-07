#!/usr/bin/env bash
# Installs the core library for Release and Debug into one prefix, then builds and runs the consumer
# project (tests/cmake/consumer) against it in both configurations.
#   tests/cmake/run_consumer.sh PREFIX [WORKDIR]
set -euo pipefail
prefix="$1"
work="${2:-build-cmake-package}"
root="$(cd "$(dirname "$0")/../.." && pwd)"
for config in Release Debug; do
  cmake -S "$root" -B "$work/install-$config" -DFASTPIPO_BUILD_PYTHON=OFF -DCMAKE_BUILD_TYPE="$config"
  cmake --build "$work/install-$config" --config "$config" --parallel
  cmake --install "$work/install-$config" --config "$config" --prefix "$prefix"
done
for config in Release Debug; do
  cmake -S "$root/tests/cmake/consumer" -B "$work/consumer-$config" -DCMAKE_BUILD_TYPE="$config" -DCMAKE_PREFIX_PATH="$prefix"
  cmake --build "$work/consumer-$config" --config "$config"
  ctest --test-dir "$work/consumer-$config" -C "$config" --output-on-failure
done
