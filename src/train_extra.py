"""Training questions beside SuperGPQA: DAPO-Math-17K (math) and RLVR-IFeval (instruction following).

Purpose : download each pinned source file (SHA-256 checked), clean it, drop questions that overlap a
          test benchmark, and write one question file per set in the shape src/benchmarks.py gives a
          benchmark question, plus the set's own scorer name:
              {"qid", "dataset", "prompt", "benchmark", "fields": {"question"}, "gold", "check"}
          prompt    = which reinit prompt of src/benchmark_prompts.py poses it (aime / ifeval);
          benchmark = which scorer of src/benchmark_score.py grades it (aime / rlvr_ifeval), so the
                      training reward (src/reward.py) uses the same code as an evaluation would.
Steps   : DAPO-Math: one row per distinct problem (the file repeats each 100-400 times), DAPO's own
            answer instruction removed, problems with conflicting answers dropped, only answers
            0-999 kept (the AIME prompt and scorer), 13-word overlap with AIME 2025 dropped.
          RLVR-IFeval: the user message is the question, its ground truth (an open-instruct function
            name and arguments) the check; 13-word overlap with IFEval's 541 test prompts dropped,
            ignoring runs that occur in many training prompts (the shared constraint wording).
Inputs  : configs/train_extra.toml; data/benchmarks/{aime,ifeval}.jsonl (src.benchmarks --build).
Outputs : <out_dir>/train.jsonl + manifest.json (counts, hashes, dropped ids), gitignored data/.
Pipeline: [train_extra] --> src/train_prep.py (reinit prompt, mix with SuperGPQA) --> slime.
Usage   : python -m src.train_extra [dapo_math rlvr_ifeval] [--overwrite]   (local; needs pyarrow)
"""
from __future__ import annotations

import argparse
import collections
import json
import re
import sys
import tomllib
import urllib.request
from pathlib import Path

from src import benchmarks
from src.config import REPO_ROOT
from src.train_data import git_commit, ngrams, sha256_file, write_jsonl

CONFIG = REPO_ROOT / "configs" / "train_extra.toml"
NAMES = ("dapo_math", "rlvr_ifeval")


def load_config(path: Path = CONFIG) -> dict:
    with Path(path).open("rb") as f:
        cfg = tomllib.load(f)
    cfg["_meta"] = {"path": str(path), "sha256": sha256_file(Path(path))}
    return cfg


def fetch(c: dict, raw_dir: Path) -> Path:
    """The pinned file: local copy if present, else download it (public, no token)."""
    path = raw_dir / c["local_name"]
    if not path.exists():
        url = f"https://huggingface.co/datasets/{c['hf_repo']}/resolve/{c['hf_revision']}/{c['hf_file']}"
        raw_dir.mkdir(parents=True, exist_ok=True)
        with urllib.request.urlopen(url) as r:
            path.write_bytes(r.read())
    got = sha256_file(path)
    if got != c["file_sha256"]:
        raise ValueError(f"{path}: sha256 {got} != pinned {c['file_sha256']}. Wrong file or revision.")
    return path


def read_parquet(path: Path, columns: list[str]):
    """Rows one batch at a time (DAPO's 1.8 M rows as one list would need several GB)."""
    import pyarrow.parquet as pq   # local build only; nothing on DeltaAI reads parquet
    for batch in pq.ParquetFile(path).iter_batches(columns=columns, batch_size=20000):
        yield from batch.to_pylist()


# ---------------------------------------------------------------- pure steps
def dapo_rows(rows, c: dict) -> tuple[list[dict], dict]:
    """Distinct problems with one 0-999 answer, in first-seen order, DAPO's wrapper removed."""
    golds: dict[str, collections.Counter] = {}
    ids: dict[str, str] = {}
    n_rows = 0
    for r in rows:
        n_rows += 1
        p = r["prompt"][0]["content"]
        golds.setdefault(p, collections.Counter())[r["reward_model"]["ground_truth"].strip()] += 1
        ids.setdefault(p, r["extra_info"]["index"])
    out, stats = [], collections.Counter(rows=n_rows, distinct=len(golds))
    for p, g in golds.items():
        if not (p.startswith(c["strip_prefix"]) and p.endswith(c["strip_suffix"])):
            raise ValueError(f"DAPO row {ids[p]} lacks the expected instruction wrapper: the file changed?")
        if len(g) > 1:
            stats["conflicting_answers"] += 1
            continue
        gold = next(iter(g))
        if not re.fullmatch(r"[0-9]{1,3}", gold):
            stats["answer_not_0_999"] += 1
            continue
        q = p[len(c["strip_prefix"]):len(p) - len(c["strip_suffix"])].strip()
        out.append({"qid": f"dapo_{ids[p]}", "dataset": "dapo_math", "prompt": c["prompt"], "benchmark": c["grader"],
                    "fields": {"question": q}, "gold": str(int(gold)), "check": None})
    return out, dict(stats)


def rlvr_rows(rows, c: dict) -> tuple[list[dict], dict]:
    """One question per distinct user message; its ground truth is the check (None values dropped,
    as open-instruct's verifier passes only the arguments that are set)."""
    out, seen, stats = [], set(), collections.Counter()
    for i, r in enumerate(rows):
        stats["rows"] += 1
        msgs = r["messages"]
        if len(msgs) != 1 or msgs[0]["role"] != "user":
            stats["not_one_user_message"] += 1
            continue
        q = msgs[0]["content"].strip()
        if q in seen:
            stats["duplicate"] += 1
            continue
        seen.add(q)
        gt = json.loads(r["ground_truth"])
        check = {k: v for k, v in gt.items() if v is not None}
        if "func_name" not in check:
            raise ValueError(f"RLVR-IFeval row {i} has no func_name in its ground truth")
        out.append({"qid": f"rlvr_ifeval_{i}", "dataset": "rlvr_ifeval", "prompt": c["prompt"], "benchmark": c["grader"],
                    "fields": {"question": q}, "gold": None, "check": check,
                    "constraint_type": r.get("constraint_type")})
    return out, dict(stats)


def decontaminate(items: list[dict], tests: list[dict], n: int, boilerplate_min: int | None = None
                  ) -> tuple[list[dict], list[dict]]:
    """Drop items that share an n-word run with a test question. With boilerplate_min, a run found in
    at least that many training items is shared template wording and is not counted."""
    test_grams = set().union(*(ngrams(t["fields"]["question"], n) for t in tests))
    grams = [ngrams(it["fields"]["question"], n) for it in items]
    if boilerplate_min:
        counts = collections.Counter(g for gs in grams for g in gs)
        test_grams = {g for g in test_grams if counts[g] < boilerplate_min}
    keep, dropped = [], []
    for it, gs in zip(items, grams):
        hit = gs & test_grams
        (dropped if hit else keep).append(it if not hit else {"qid": it["qid"], "n_shared_runs": len(hit)})
    return keep, dropped


# ---------------------------------------------------------------- one set
def build(name: str, cfg: dict, overwrite: bool = False) -> Path:
    c, g = cfg[name], cfg["general"]
    out_dir = REPO_ROOT / c["out_dir"]
    if (out_dir / "train.jsonl").exists() and not overwrite:
        sys.exit(f"{out_dir} already has train.jsonl; pass --overwrite to replace it")
    src = fetch(c, REPO_ROOT / g["raw_dir"])
    if name == "dapo_math":
        items, stats = dapo_rows(read_parquet(src, ["prompt", "reward_model", "extra_info"]), c)
    else:
        items, stats = rlvr_rows(read_parquet(src, ["messages", "ground_truth", "constraint_type"]), c)
    tests = benchmarks.load_items(c["decontam_against"])
    items, dropped = decontaminate(items, tests, g["ngram_drop"], c.get("boilerplate_min_prompts"))
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest = {
        "config": cfg["_meta"], "source": {k: c[k] for k in ("hf_repo", "hf_revision", "hf_file", "file_sha256")},
        "stats": stats, "decontam": {"against": c["decontam_against"], "n_tests": len(tests), "ngram": g["ngram_drop"],
                                     "dropped": dropped},
        "n_questions": len(items), "train_sha256": write_jsonl(out_dir / "train.jsonl", items), "git_commit": git_commit(),
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2))
    print(f"[train_extra] {name}: {len(items)} questions ({stats}; {len(dropped)} dropped for overlap with "
          f"{c['decontam_against']}) -> {out_dir}", flush=True)
    return out_dir


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("names", nargs="*", default=list(NAMES), help=f"default: {NAMES}")
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args(argv)
    cfg = load_config()
    for n in args.names:
        build(n, cfg, args.overwrite)


if __name__ == "__main__":
    main()
