"""Score AIME, IFEval, LiveCodeBench and AA-LCR answers: for a finished run, and as training reward.

Purpose : one place that decides whether a benchmark answer is correct, so evaluation and training
          (src/reward.py) can never score differently. GPQA keeps src/extract.py + src/score.py.
Rules   : only the visible text counts (after </think> or </analysis>; never closed = no answer), and
          a truncated answer is wrong, as for GPQA.
            aime           the last \\boxed{} holds the gold integer
                           lenient: the last \\boxed{} anywhere, reasoning included
            ifeval         every instruction followed, official strict check
                           lenient: the official loose check
            livecodebench  the last ``` code block passes every test (src/lcb_exec.py)
            rlvr_ifeval    (training only, RLVR-IFeval questions) open-instruct's own check of the one
                           constraint, src/third_party/open_instruct; an error in a check = not followed
            aa_lcr         equal to the official answer after normalisation, else the verdict of the
                           official LLM equality-checker prompt (src/judge_lcr.py). Without a verdict
                           the answer is "unjudged": reported, and NOT counted as correct.
Inputs  : runs/<run>_<benchmark>/generations.jsonl and run_meta.jsonl; data/benchmarks/<name>.jsonl;
          lcb_results.jsonl (LiveCodeBench) or judgements.jsonl (AA-LCR) in the run folder.
Outputs : scored.jsonl, summary.json, summary.md in the run folder; the raw log is never edited.
Usage   : python3 -m src.benchmark_score runs/pilot_4b_v3_aime [--overwrite]
"""
from __future__ import annotations

import argparse
import functools
import hashlib
import json
import re
import sys
from pathlib import Path

from src import benchmarks, extract, lcb_exec
from src.config import REPO_ROOT, load_config
from src.score import fmt, latest_per_key, paired_all, read_jsonl, repetition_rate, run_timing, summarize_mode

TURN_END = "<|im_end|>"
FINAL_ANSWER = re.compile(r"^[\s*_#>]*final answer[\s*_]*:[\s*_]*(\S.*?)[\s*_]*$", re.I | re.M)


def final_text(output_text: str | None, mode: str) -> str:
    """The visible answer, without the end-of-turn token and surrounding blank space."""
    return extract.split_output(output_text or "", mode)["visible"].replace(TURN_END, "").strip()


# ---------------------------------------------------------------- one rule per benchmark
def last_boxed(text: str) -> str | None:
    """Content of the last complete \\boxed{...}, nested braces included."""
    for m in reversed(list(re.finditer(r"\\boxed\s*\{", text))):
        depth = 1
        for i in range(m.end(), len(text)):
            depth += (text[i] == "{") - (text[i] == "}")
            if depth == 0:
                return text[m.end():i]
    return None


def aime_integer(boxed: str | None) -> str | None:
    """'m+n = 1{,}041' -> '1041', '073' -> '73'; None if it is not one plain integer."""
    if boxed is None:
        return None
    t = re.sub(r"\\(?:text|mathrm|mathbf)\s*\{([^{}]*)\}", r"\1", boxed).split("=")[-1]
    t = re.sub(r"\^\{?\\circ\}?|\\[,;! ]|[{}$]", "", t).strip().rstrip(".")
    # commas only as thousands separators, no inner spaces: "1,2" and "5 10" are two values, not one
    return str(int(t.replace(",", ""))) if re.fullmatch(r"[0-9]{1,9}|[0-9]{1,3}(,[0-9]{3})+", t) else None


def extract_code(visible: str) -> str:
    """The last fenced block, exactly as the official lcb_runner/utils/extraction_utils.py."""
    lines = visible.split("\n")
    fences = [i for i, line in enumerate(lines) if "```" in line]
    return "\n".join(lines[fences[-2] + 1:fences[-1]]) if len(fences) >= 2 else ""


@functools.lru_cache(maxsize=1)
def _ifeval_registry() -> dict:
    """The official checkers. Their packages live in [general] deps_dir (src.benchmarks --install-deps)."""
    deps = REPO_ROOT / benchmarks.load_config()["general"]["deps_dir"]
    sys.path.insert(0, str(deps))   # first: the pinned versions decide the score, whatever the container has
    import langdetect
    import nltk
    nltk.data.path.insert(0, str(deps / "nltk_data"))
    langdetect.DetectorFactory.seed = 0   # langdetect is random by default: same text, same verdict
    from src.third_party.ifeval.instructions_registry import INSTRUCTION_DICT
    return INSTRUCTION_DICT


@functools.lru_cache(maxsize=1)
def _rlvr_functions() -> dict:
    """open-instruct's checks (IF_FUNCTIONS_MAP); langdetect from the same pinned deps_dir as IFEval's."""
    deps = REPO_ROOT / benchmarks.load_config()["general"]["deps_dir"]
    if str(deps) not in sys.path:
        sys.path.insert(0, str(deps))
    from src.third_party.open_instruct.if_functions import IF_FUNCTIONS_MAP
    return IF_FUNCTIONS_MAP


def rlvr_follow(check: dict, response: str) -> bool:
    """open-instruct's IFEvalVerifier: IF_FUNCTIONS_MAP[func_name](response, **the arguments that are set).
    A check that raises (e.g. json on odd text) counts as not followed, never as a crash of training."""
    args = {k: v for k, v in check.items() if k != "func_name" and v is not None}
    fn = _rlvr_functions()[check["func_name"]]   # outside the try: a missing package or check stops the run
    try:
        return bool(fn(response, **args))
    except Exception:
        return False


def ifeval_follow(prompt: str, check: dict, response: str) -> tuple[list[bool], list[bool]]:
    """(strict, loose) per instruction: official evaluation_lib.test_instruction_following_*."""
    lines = response.split("\n")
    variants = [response, "\n".join(lines[1:]).strip(), "\n".join(lines[:-1]).strip(), "\n".join(lines[1:-1]).strip()]
    variants += [v.replace("*", "") for v in variants]
    strict, loose = [], []
    for name, kwargs in zip(check["instruction_id_list"], check["kwargs"], strict=True):
        ins = _ifeval_registry()[name](name)
        ins.build_description(**kwargs)
        args = ins.get_instruction_args()
        if args and "prompt" in args:
            ins.build_description(prompt=prompt)
        ok = [bool(v.strip() and ins.check_following(v)) for v in variants]
        strict.append(ok[0])
        loose.append(any(ok))
    return strict, loose


def normalize_answer(text: str) -> str:
    """For AA-LCR's exact match: case, spacing, quotes and a final full stop do not matter."""
    return re.sub(r"\s+", " ", re.sub(r"[*_`\"']", "", text)).strip().rstrip(".").lower()


def candidate_sha(visible: str) -> str:
    return hashlib.sha256(visible.encode("utf-8", "replace")).hexdigest()


def grade(benchmark: str, item: dict, output_text: str | None, mode: str,
          lcb_result=None, verdict: str | None = None) -> dict:
    """Correctness of one complete answer. item needs fields / gold / check (src/benchmarks.py);
    lcb_result(code) returns src/lcb_exec.run_answer's result. correct is None only for an AA-LCR
    answer that still needs the judge."""
    visible = final_text(output_text, mode)
    out = {"correct": False, "lenient_correct": False, "extracted": None, "rule": f"{benchmark}_v1", "detail": {}}
    lenient = None
    if benchmark == "aime":
        out["extracted"] = aime_integer(last_boxed(visible))
        out["correct"] = out["extracted"] == item["gold"]
        lenient = aime_integer(last_boxed(output_text or ""))
        out["lenient_correct"] = lenient == item["gold"]
        answered = out["extracted"] is not None
    elif benchmark == "ifeval":
        answered = bool(visible)
        if answered:
            strict, loose = ifeval_follow(item["fields"]["question"], item["check"], visible)
            out.update(correct=all(strict), lenient_correct=all(loose),
                       detail={"instructions": item["check"]["instruction_id_list"], "followed": strict,
                               "followed_loose": loose})
    elif benchmark == "rlvr_ifeval":
        answered = bool(visible)
        if answered:
            ok = rlvr_follow(item["check"], visible)
            out.update(correct=ok, lenient_correct=ok, detail={"func_name": item["check"]["func_name"]})
    elif benchmark == "livecodebench":
        code = extract_code(visible)
        answered = bool(code)
        if answered:
            res = lcb_result(code)
            out.update(correct=res["passed"], lenient_correct=res["passed"],
                       detail={"n_tests": res["n_tests"], "result": res["detail"]})
    elif benchmark == "aa_lcr":
        answered = bool(visible)
        if answered:
            lines = FINAL_ANSWER.findall(visible)
            out["extracted"] = lines[-1] if lines else None
            exact = normalize_answer(lines[-1] if lines else visible) == normalize_answer(item["gold"])
            out["correct"] = True if exact else None if verdict is None else verdict == "CORRECT"
            out["lenient_correct"] = bool(out["correct"])
            out["detail"] = {"decided_by": "exact match" if exact else "judge" if verdict else None}
    else:
        raise ValueError(f"unknown benchmark {benchmark!r}")
    if not answered:
        out["rule"] = "no_answer"
    out["lenient"] = lenient if benchmark == "aime" else out["extracted"]
    return out


# ---------------------------------------------------------------- a finished run
def score_record(rec: dict, benchmark: str, item: dict, cfg: dict, lcb_result=None, verdict=None) -> dict:
    """rec + the same score fields src/score.py writes, so its summary code is shared."""
    g = {"correct": False, "lenient_correct": False, "extracted": None, "lenient": None, "detail": {}}
    if rec.get("error") or rec.get("output_text") is None:
        outcome, g["rule"] = "error", "generation_error"
    elif rec.get("finish_reason") == "length":   # wrong whatever it says: no code to run, nothing to judge
        outcome = g["rule"] = "truncated"
    else:
        g = grade(benchmark, item, rec["output_text"], rec["mode"], lcb_result, verdict)
        outcome = ("no_answer" if g["rule"] == "no_answer" else
                   "unjudged" if g["correct"] is None else "correct" if g["correct"] else "wrong")
    text = rec.get("output_text") or ""
    return {**rec, "correct": outcome == "correct", "outcome": outcome,
            "truncated": rec.get("finish_reason") == "length",
            "extracted_answer": g["extracted"], "extraction_rule": g["rule"], "extraction_detail": g["detail"],
            "lenient_correct": bool(g["lenient_correct"]), "lenient_answer": g["lenient"],
            "scoring_rule_version": f"{benchmark}_v1",
            "n_analysis_open_tags": text.count("<analysis>"), "n_analysis_close_tags": text.count("</analysis>"),
            "repetition_rate": repetition_rate(rec.get("output_token_ids"), cfg["scoring"].get("repetition_ngram"))}


# Keys of score.summarize_mode that mean something for these benchmarks (no letters, no v2 rule).
SUMMARY_KEYS = ("n_records", "n_questions", "samples_per_question_max", "n_correct", "accuracy", "ci", "ci_method",
                "n_correct_lenient", "accuracy_lenient", "ci_lenient", "outcomes", "finish_reasons", "truncation_rate", "n_errors",
                "tokens_output", "tokens_think", "tokens_analysis", "tokens_visible", "tokens_input",
                "tokens_output_when_correct", "tokens_output_when_not_correct", "n_reopened_analysis",
                "n_multiple_analysis_close", "repetition_rate", "n_looping", "wall_time_s")


def summarize(scored: list[dict], benchmark: str, cfg: dict, source: str, corrupt: list, timing: dict | None) -> dict:
    modes = [m for m in cfg["prompt"]["modes"] if any(r["mode"] == m for r in scored)]
    per_mode = {}
    for m in modes:
        recs = [r for r in scored if r["mode"] == m]
        s = summarize_mode(recs, cfg["scoring"]["ci_level"], cfg["scoring"].get("loop_threshold"))
        per_mode[m] = {k: s[k] for k in SUMMARY_KEYS} | {"n_unjudged": s["outcomes"].get("unjudged", 0)}
        if benchmark == "ifeval":       # errors, truncations and empty answers follow nothing
            per_mode[m]["instruction_accuracy"] = (sum(sum(r["extraction_detail"].get("followed", [])) for r in recs)
                                                   / sum(r["n_instructions"] for r in recs))
    return {"benchmark": benchmark, "source": source, "run_ids": sorted({r["run_id"] for r in scored}),
            "corrupt_lines": corrupt, "run_timing": timing, "per_mode": per_mode, "paired": paired_all(scored, modes),
            "scoring": {"rule": f"{benchmark}_v1", "config_sha256": cfg["_meta"]["sha256"],
                        "benchmarks_sha256": benchmarks.load_config()["_meta"]["sha256"]}}


LENIENT = {"aime": "last \\boxed{} anywhere", "ifeval": "official loose check"}


def to_markdown(s: dict) -> str:
    modes, b = list(s["per_mode"]), s["benchmark"]
    lines = [f"# {b}: {', '.join(s['run_ids'])}", "", "| metric | " + " | ".join(modes) + " |",
             "|---" * (len(modes) + 1) + "|"]

    def row(label, f):
        lines.append(f"| {label} | " + " | ".join(str(f(s["per_mode"][m])) for m in modes) + " |")
    row("accuracy", lambda d: f"{d['accuracy']:.3f} [{fmt(d['ci'][0], 3)}, {fmt(d['ci'][1], 3)}]")
    row("correct / records", lambda d: f"{d['n_correct']} / {d['n_records']}")
    if b in LENIENT:
        row(f"accuracy, lenient ({LENIENT[b]})", lambda d: f"{d['accuracy_lenient']:.3f}")
    if b == "ifeval":
        row("instructions followed (strict)", lambda d: f"{d['instruction_accuracy']:.3f}")
    row("outcomes", lambda d: ", ".join(f"{k} {v}" for k, v in sorted(d["outcomes"].items())))
    row("output tokens mean / median / p95 / max",
        lambda d: " / ".join(fmt(d["tokens_output"].get(k), 0) for k in ("mean", "median", "p95", "max")))
    row("output tokens mean: correct vs not",
        lambda d: f"{fmt(d['tokens_output_when_correct'].get('mean'), 0)} vs "
                  f"{fmt(d['tokens_output_when_not_correct'].get('mean'), 0)}")
    row("truncation rate", lambda d: f"{d['truncation_rate']:.3f}")
    row("looping outputs", lambda d: d["n_looping"])
    row("outputs opening another <analysis>", lambda d: d["n_reopened_analysis"])
    row("input tokens mean", lambda d: fmt(d["tokens_input"].get("mean"), 0))
    if n := sum(d["n_unjudged"] for d in s["per_mode"].values()):
        lines += ["", f"**{n} answers are unjudged and not counted as correct, so the accuracies above are lower "
                      "bounds.** Run `python3 -m src.judge_lcr <run folder>`, then score again with --overwrite."]
    if s["corrupt_lines"]:
        lines += ["", f"**{len(s['corrupt_lines'])} unreadable log line(s)**"]
    return "\n".join(lines) + "\n"


def run_benchmark(run_dir: Path) -> str:
    """Which benchmark a run folder holds, from its run_meta.jsonl."""
    starts = [e for e in read_jsonl(run_dir / "run_meta.jsonl")[0] if e.get("event") == "start"]
    names = {e.get("benchmark") for e in starts}
    if len(names) != 1 or not names <= set(benchmarks.NAMES):
        raise ValueError(f"{run_dir}: benchmark {sorted(map(str, names))} in run_meta.jsonl, expected one of "
                         f"{benchmarks.NAMES} (GPQA runs are scored by src.score)")
    return names.pop()


def load_judgements(run_dir: Path) -> dict:
    """(answer key, answer hash) -> verdict; a verdict never applies to another answer text."""
    path = run_dir / "judgements.jsonl"
    rows = read_jsonl(path)[0] if path.exists() else []
    return {(r["qid"], r["sample_idx"], r["mode"], r["candidate_sha256"]): r["verdict"] for r in rows}


def answer_key(rec: dict) -> tuple:
    return rec["qid"], rec["sample_idx"], rec["mode"], candidate_sha(final_text(rec.get("output_text"), rec["mode"]))


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("run_dir", type=Path)
    ap.add_argument("--overwrite", action="store_true", help="replace existing scored/summary files")
    args = ap.parse_args(argv)
    run_dir = args.run_dir
    cfg = load_config(run_dir / "control.toml")     # the run's own copy, as check_run.py uses
    benchmark = run_benchmark(run_dir)
    targets = [run_dir / n for n in ("scored.jsonl", "summary.json", "summary.md")]
    if not args.overwrite and any(t.exists() for t in targets):
        sys.exit(f"{run_dir} is already scored; use --overwrite")
    items = {i["qid"]: i for i in benchmarks.load_items(benchmark)}
    records, corrupt = read_jsonl(run_dir / "generations.jsonl")
    records, _ = latest_per_key(records)

    lcb, verdicts = {}, load_judgements(run_dir)
    if benchmark == "livecodebench":
        path = run_dir / "lcb_results.jsonl"
        if not path.exists():
            sys.exit(f"{path} missing: run scripts/deltaai/score_run.sh (it executes the answers in a sandbox)")
        lcb = {r["key"]: r for r in read_jsonl(path)[0]}

    scored = []
    for r in records:
        item = items[r["qid"]]
        # a missing code result raises KeyError: an answer whose code never ran must not pass as wrong
        s = score_record(r, benchmark, item, cfg, lambda code, q=r["qid"]: lcb[lcb_exec.key(q, code)],
                         verdicts.get(answer_key(r)) if verdicts else None)
        if benchmark == "ifeval":
            s["n_instructions"] = len(item["check"]["instruction_id_list"])
        scored.append(s)
    summary = summarize(scored, benchmark, cfg, (run_dir / "generations.jsonl").as_posix(), corrupt,
                        run_timing(run_dir / "run_meta.jsonl"))
    with targets[0].open("w", encoding="utf-8", newline="\n") as f:
        for r in scored:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    targets[1].write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    targets[2].write_text(to_markdown(summary), encoding="utf-8")
    print(to_markdown(summary))
    return 0


if __name__ == "__main__":
    sys.exit(main())
