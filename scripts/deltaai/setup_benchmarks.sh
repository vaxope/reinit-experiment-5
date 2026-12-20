#!/usr/bin/env bash
# scripts/deltaai/setup_benchmarks.sh: one-time preparation of AIME, IFEval, LiveCodeBench and AA-LCR
# on a DeltaAI LOGIN node (no GPU, no job). Run it from the repository, after setup.sh:
#     bash scripts/deltaai/setup_benchmarks.sh
# It downloads the pinned public question files (about 160 MB, SHA-256 checked) and installs the few
# packages of the official IFEval checker into data/benchmarks/deps (gitignored; the container itself
# is not changed). src/benchmarks.py does the work. Undo: delete data/benchmarks.
set -euo pipefail
cd "$(dirname "$0")/../.."
source scripts/deltaai/env.sh
source scripts/deltaai/common.sh
run "$PYTHON" -m src.benchmarks --install-deps --build
echo "Benchmarks ready. Next: scripts/deltaai/submit.sh pilot --dry-run"
