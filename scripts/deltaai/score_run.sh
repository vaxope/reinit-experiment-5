#!/usr/bin/env bash
# scripts/deltaai/score_run.sh: check and score one finished run folder, whatever its benchmark.
#
# Usage:  bash scripts/deltaai/score_run.sh runs/<run>      (called by run_control.sbatch after the
#         server has stopped; safe to run again, existing scores are replaced)
# Steps:  1. src/check_run.py (mechanical checks)
#         2. LiveCodeBench only: run the model-written programs in a SANDBOX, a second container that
#            sees nothing but src/ (read-only): no home, no /projects, no host environment and, if
#            the node allows it, no network. Compute node only, never a login node.
#         3. GPQA -> src/score.py; the others -> src/benchmark_score.py. AA-LCR answers that are not
#            an exact match stay "unjudged" until src/judge_lcr.py is run by hand (its key is never
#            copied to DeltaAI).
# Exit status: non-zero if scoring failed or check_run found problems.
set -euo pipefail
if [ -f "$(dirname "$0")/env.sh" ]; then source "$(dirname "$0")/env.sh"; fi   # run by hand, not only from the job
source "$(dirname "$0")/common.sh"
cd "$REPO_DIR"
RUN="${1:?usage: score_run.sh runs/<run>}"
export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}"

echo "[score] ---- $RUN"
check=0
run "$PYTHON" -m src.check_run "$RUN" || check=$?

benchmark=$(sed -n 's/.*"benchmark": "\([a-z_]*\)".*/\1/p' "$RUN/run_meta.jsonl" | head -n 1)
if [ -z "$benchmark" ]; then
  run "$PYTHON" -m src.score "$RUN/generations.jsonl" --config "$RUN/control.toml" --overwrite
  exit "$check"
fi

if [ "$benchmark" = livecodebench ]; then
  if [ "${#CONTAINER[@]}" -gt 0 ]; then
    [ -n "${SLURM_JOB_ID:-}" ] || { echo "[score] model-written code runs only inside a Slurm job"; exit 1; }
    SANDBOX=(apptainer exec --containall --no-home --bind "$REPO_DIR/src:/gar/src:ro" --pwd /tmp)
    if "${SANDBOX[@]}" --net --network none "$SGLANG_SIF" true 2>/dev/null; then
      SANDBOX+=(--net --network none)
    else
      echo "[score] NOTE: this node does not allow a container without network; the other limits still apply"
    fi
    SANDBOX+=("$SGLANG_SIF" "$PYTHON" /gar/src/lcb_exec.py)
  else
    SANDBOX=("$PYTHON" src/lcb_exec.py)   # local tests only
  fi
  run "$PYTHON" -m src.lcb_exec --export "$RUN"
  "${SANDBOX[@]}" --run < "$RUN/lcb_payload.jsonl" > "$RUN/lcb_results.jsonl.part"
  mv "$RUN/lcb_results.jsonl.part" "$RUN/lcb_results.jsonl"
  rm -f "$RUN/lcb_payload.jsonl"          # rebuilt from the log at any time; holds all tests, large
fi
run "$PYTHON" -m src.benchmark_score "$RUN" --overwrite
exit "$check"
