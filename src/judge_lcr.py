"""Ask an LLM judge whether AA-LCR answers match the official answers.

Purpose : AA-LCR answers are free text, so the benchmark itself is scored by an LLM equality checker.
          This sends the official v1.1 checker prompts (dataset card @ 9a77ef56) to the endpoint in
          configs/benchmarks.toml [aa_lcr]. The official judge is another model, so treat the scores
          as our own measure, the same for control and trained runs, not as leaderboard numbers.
Sends   : to judge_url: the AA-LCR question, its official answer and the model's visible answer (in default
          mode that includes the reasoning it wrote). Never the documents, the hidden reasoning or
          <analysis> block, or anything from another benchmark.
Inputs  : runs/<run>_aa_lcr/generations.jsonl, data/benchmarks/aa_lcr.jsonl, the key file.
Output  : judgements.jsonl in the run folder: one line per judged answer, with the raw reply.
          Re-running judges only what is missing; a failed call is reported and can be retried.
Pipeline: generate.py -> [judge_lcr, by hand, never inside a job] -> benchmark_score.py --overwrite.
Usage   : python3 -m src.judge_lcr runs/pilot_4b_v3_aa_lcr
"""
from __future__ import annotations

import argparse
import json
import sys
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from src import benchmark_score, benchmarks
from src.score import latest_per_key, read_jsonl

SYSTEM = """Decide whether the CANDIDATE ANSWER is correct or incorrect against the OFFICIAL ANSWER.
Note the following points when assessing correctness:

- Numbers should still match when they are the same value written differently, e.g., a
  percentage, a count of percentage points, and the equivalent decimal fraction are the same
  value: 0.675, "67.5%" and "67.5 percentage points" all match. So do different scales
  (thousand, million, bn) and different notations (thousands separators, currency symbols,
  LaTeX markup, and numbers written as words).
- Where the question asks for a particular format (e.g., a percentage, a number of decimal
  places, a unit, a rounding, or an ordering) the CANDIDATE ANSWER must meet it. If the
  question asks for no particular format, accept any equivalent form.
- In cases where the question asks for an ordered list, a title, honorific or article added
  to an entry in the CANDIDATE ANSWER can change where that entry sorts. Accept the ordering
  if it is correct either with those additions or without them.
- Grade the value the CANDIDATE ANSWER finally commits to, and it must commit to one. Values
  reached while working, and alternatives it considers and sets aside, do not count. If it
  offers several values without selecting one, it is incorrect even if one of them is right.
  Hedging is fine as long as one clearly definitive answer is given."""

USER = """Assess whether the following CANDIDATE ANSWER is CORRECT or INCORRECT.
For the CANDIDATE ANSWER to be correct, it must be consistent with the OFFICIAL ANSWER.

The question, for reference only: START QUESTION {question}

END QUESTION

The OFFICIAL ANSWER: {official}

END OFFICIAL ANSWER

BEGIN CANDIDATE ANSWER TO ASSESS

{candidate}

END CANDIDATE ANSWER TO ASSESS

Reply as JSON, with a verdict of CORRECT or INCORRECT."""


def parse_verdict(reply: str) -> str:
    """The "verdict" of the JSON reply. Anything else raises: never guessed."""
    v = json.loads(reply[reply.index("{"):reply.rindex("}") + 1])
    v = str({k.lower(): x for k, x in v.items()}["verdict"]).strip().upper()
    if v not in ("CORRECT", "INCORRECT"):
        raise ValueError(f"verdict {v!r}")
    return v


def ask(cfg: dict, key: str, job: dict) -> tuple[str, str]:
    """(verdict, raw reply) for one answer."""
    user = USER.format(question=job["question"], official=job["official"], candidate=job["candidate"])
    body = {"model": cfg["judge_model"], "response_format": {"type": "json_object"},
            "messages": [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user}]}
    req = urllib.request.Request(cfg["judge_url"], data=json.dumps(body).encode(), headers={
        "Content-Type": "application/json", "Authorization": f"Bearer {key}"})
    with urllib.request.urlopen(req, timeout=cfg["judge_timeout_s"]) as r:
        reply = json.loads(r.read())["choices"][0]["message"]["content"]
    return parse_verdict(reply), reply


def pending(run_dir: Path) -> list[dict]:
    """Complete answers that are neither an exact match nor judged yet."""
    items = {i["qid"]: i for i in benchmarks.load_items("aa_lcr")}
    done = benchmark_score.load_judgements(run_dir)
    out = []
    for r in latest_per_key(read_jsonl(run_dir / "generations.jsonl")[0])[0]:
        if r.get("error") or r.get("finish_reason") == "length":
            continue
        k, item = benchmark_score.answer_key(r), items[r["qid"]]
        if k not in done and benchmark_score.grade("aa_lcr", item, r["output_text"], r["mode"])["correct"] is None:
            out.append({"qid": k[0], "sample_idx": k[1], "mode": k[2], "candidate_sha256": k[3],
                        "question": item["fields"]["question"], "official": item["gold"],
                        "candidate": benchmark_score.final_text(r["output_text"], r["mode"])})
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("run_dir", type=Path)
    args = ap.parse_args(argv)
    if (b := benchmark_score.run_benchmark(args.run_dir)) != "aa_lcr":
        sys.exit(f"{args.run_dir} is a {b} run; only aa_lcr needs a judge")
    cfg = benchmarks.load_config()["aa_lcr"]
    key_file = Path(cfg["judge_key_file"]).expanduser()
    if not key_file.exists():
        sys.exit(f"no judge key at {key_file} ([aa_lcr] judge_key_file)")
    key = key_file.read_text(encoding="utf-8").strip()
    jobs, failed = pending(args.run_dir), 0
    print(f"[judge_lcr] {len(jobs)} answers to judge with {cfg['judge_model']} at {cfg['judge_url']}")
    with ThreadPoolExecutor(cfg["judge_workers"]) as pool, \
            (args.run_dir / "judgements.jsonl").open("a", encoding="utf-8") as f:
        futures = {pool.submit(ask, cfg, key, j): j for j in jobs}
        for fut in as_completed(futures):
            j = futures[fut]
            try:
                verdict, reply = fut.result()
            except Exception as e:      # reported and left unjudged; the next call retries it
                failed += 1
                print(f"[judge_lcr] {j['qid']}/{j['mode']}: {type(e).__name__}: {str(e)[:200]}")
                continue
            f.write(json.dumps({k: j[k] for k in ("qid", "sample_idx", "mode", "candidate_sha256")}
                               | {"verdict": verdict, "reply": reply, "judge_model": cfg["judge_model"]}) + "\n")
            f.flush()
    print(f"[judge_lcr] {len(jobs) - failed} judged, {failed} failed"
          + (" (run the same command again)" if failed else ""))
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
