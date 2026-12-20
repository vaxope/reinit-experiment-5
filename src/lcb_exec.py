"""Run LiveCodeBench answers against their tests, with the official grading code.

Purpose : execute model-written Python, which is UNTRUSTED code, away from everything else. Each
          answer runs in its own process with a memory limit, a time limit and an empty working
          folder; scripts/deltaai/score_run.sh runs that whole step in a container that sees only
          src/ (read-only): no home, no /projects and, where the node allows it, no network.
          The grading itself is LiveCodeBench's testing_util.py (src/third_party/livecodebench).
Steps   : --export RUN_DIR   (normal container) answers + tests -> RUN_DIR/lcb_payload.jsonl
          --run              (sandbox) payload on stdin -> results on stdout
          --one FILE         (internal) grade the single answer on stdin, write the result to FILE
Outputs : one result per distinct (question, code): {"key", "passed", "n_tests", "detail"}.
Pipeline: generate.py --benchmark livecodebench -> [lcb_exec] -> benchmark_score.py.
Linux only: the official code uses SIGALRM for its time limits.
Standard library only, and no other src import at module level, so the sandbox needs nothing else.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import signal
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

if __name__ == "__main__":      # started by path inside the sandbox
    sys.path[0] = str(Path(__file__).resolve().parent.parent)


def key(qid: str, code: str) -> str:
    """Results are looked up by question AND code, so a result can never be used for another answer."""
    return f"{qid}|{hashlib.sha256(code.encode('utf-8', 'replace')).hexdigest()}"


def grade_here(code: str, tests: dict, timeout_s: int) -> dict:
    """Official grading in THIS process. It disables os functions, so call it only in a child."""
    from src.third_party.livecodebench.testing_util import run_test
    sys.set_int_max_str_digits(50000)   # as the official compute_code_generation_metrics.py
    n = len(tests["inputs"])
    try:
        results, meta = run_test({"input_output": json.dumps(tests)}, test=code, timeout=timeout_s)
    except BaseException as e:   # e.g. an answer that calls sys.exit() while it is loaded
        results, meta = [-4], {"error_message": f"{type(e).__name__}: {e}"}
    passed = n > 0 and len(results) == n and all(r > 0 for r in results)
    return {"passed": passed, "n_tests": n, "detail": "ok" if passed else str(meta.get("error_message"))[:300]}


def _one(result_file: str) -> None:
    import resource
    job = json.loads(sys.stdin.read())
    limit = int(job["memory_gb"] * 1024 ** 3)
    resource.setrlimit(resource.RLIMIT_AS, (limit, limit))
    with open(result_file, "w", encoding="utf-8") as f:    # opened before the answer's code runs
        json.dump(grade_here(job["code"], job["tests"], job["timeout_s"]), f)
        f.flush()
        os._exit(0)     # skip exit handlers the answer may have registered


def run_answer(code: str, tests: dict, timeout_s: int, memory_gb: float) -> dict:
    """Grade one answer in a child process; never raises for anything the answer does."""
    n = len(tests["inputs"])
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        result, work = Path(tmp) / "result.json", Path(tmp) / "work"
        work.mkdir()
        # A minimal environment: no keys, tokens or paths of the caller reach the answer's code.
        env = {"PATH": os.environ.get("PATH", ""), "HOME": str(work), "TMPDIR": str(work),
               "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1", "PYTHONDONTWRITEBYTECODE": "1"}
        p = subprocess.Popen([sys.executable, str(Path(__file__).resolve()), "--one", str(result)], cwd=work,
                             env=env, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                             start_new_session=True)
        job = json.dumps({"code": code, "tests": tests, "timeout_s": timeout_s, "memory_gb": memory_gb})
        try:
            p.communicate(job.encode(), timeout=(timeout_s + 1) * n + 5)   # the official global limit
        except subprocess.TimeoutExpired:
            return {"passed": False, "n_tests": n, "detail": "global time limit"}
        finally:
            try:
                os.killpg(p.pid, signal.SIGKILL)    # also anything the answer started
            except ProcessLookupError:
                pass
            p.wait()
        try:
            return json.loads(result.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return {"passed": False, "n_tests": n, "detail": f"process died (exit {p.returncode}), e.g. out of memory"}


def export(run_dir: Path) -> None:
    """Every distinct complete answer of a run that contains code, with its tests and the limits."""
    from src import benchmark_score, benchmarks
    from src.score import latest_per_key, read_jsonl
    cfg = benchmarks.load_config()["livecodebench"]
    items = {i["qid"]: i for i in benchmarks.load_items("livecodebench")}
    records, _ = latest_per_key(read_jsonl(run_dir / "generations.jsonl")[0])
    jobs = {}
    for r in records:
        code = benchmark_score.extract_code(benchmark_score.final_text(r.get("output_text"), r["mode"]))
        if code and r.get("finish_reason") != "length":     # a truncated answer is wrong without running it
            k = key(r["qid"], code)
            jobs[k] = {"key": k, "code": code, "tests": items[r["qid"]]["check"], "timeout_s": cfg["timeout_s"],
                       "memory_gb": cfg["memory_gb"], "workers": cfg["workers"]}
    out = run_dir / "lcb_payload.jsonl"
    with out.open("w", encoding="utf-8", newline="\n") as f:
        f.writelines(json.dumps(j) + "\n" for j in jobs.values())
    print(f"[lcb_exec] {len(jobs)} distinct answers with code -> {out}", file=sys.stderr)


def run_all() -> None:
    jobs = [json.loads(line) for line in sys.stdin if line.strip()]
    if not jobs:
        return
    with ThreadPoolExecutor(jobs[0]["workers"]) as pool:
        done = pool.map(lambda j: run_answer(j["code"], j["tests"], j["timeout_s"], j["memory_gb"]), jobs)
        for i, (j, r) in enumerate(zip(jobs, done), 1):
            print(json.dumps({"key": j["key"], **r}), flush=True)
            if i % 20 == 0 or i == len(jobs):
                print(f"[lcb_exec] {i}/{len(jobs)} graded", file=sys.stderr, flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--export", metavar="RUN_DIR", type=Path)
    g.add_argument("--run", action="store_true")
    g.add_argument("--one", metavar="FILE")
    a = ap.parse_args()
    if a.export:
        export(a.export)
    elif a.run:
        run_all()
    else:
        _one(a.one)
