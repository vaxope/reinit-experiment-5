"""Compare a trained model's evaluation with the control run, mode by mode.

Purpose : the headline table of the training experiment: for each mode (think, default, reinit),
          the untrained baseline ([job] control_run_id) next to the trained model on the SAME questions,
          samples, option orders and settings:
            accuracy (rule v3, the official one) with its 95% CI, clustered by question as in
            src/score.py; accuracy (lenient) with CI; truncation rate; output tokens (median,
            p90, mean); median output tokens of correct answers; and the trained-minus-control
            change for each.
          Every number is recomputed from the two scored.jsonl files (src/score.py output),
          nothing is typed in by hand.
Checks  : both runs must cover the same (qid, sample_idx, mode) keys, use the same scoring rule,
          and agree on every record's SAME_FIELDS (model, prompt and template hashes, sampling,
          option order, gold, exact input text); otherwise the comparison is refused. So e.g. the
          2B control_v1 (old prompts) can never be set against a 4B trained evaluation.
Inputs  : runs/<baseline>/scored.jsonl, runs/<trained>/scored.jsonl, configs/control.toml.
Output  : a Markdown table on stdout (paste into the vault note); --json for machine use.
Pipeline: eval_trained.sbatch -> score.py -> [compare_runs] -> vault report.
Usage   : python3 -m src.compare_runs runs/control_4b_v2 runs/eval_train_reinit_4b_dapo_v2_step40 [--json]
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
from collections import defaultdict
from pathlib import Path

from src.config import load_config
from src.score import clustered_ci, wilson_ci

P90 = 0.90   # the token percentile reported beside the median (as in the report)
# Per-record fields that must be identical in baseline and trained run for the same key: same base
# model (a trained run keeps the base name; its model_revision is "trained:<sha>", so that may
# differ), same prompt and chat template, same sampling, same options in the same order.
SAME_FIELDS = ("model", "prompt_hash", "chat_template_hash", "sampling_params", "option_order", "gold",
               "input_text")


def load_scored(run_dir: Path) -> list[dict]:
    with (Path(run_dir) / "scored.jsonl").open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def percentile(values: list[float], q: float) -> float:
    v = sorted(values)
    if not v:
        return float("nan")
    i = q * (len(v) - 1)            # linear interpolation between closest ranks
    lo = int(i)
    hi = min(lo + 1, len(v) - 1)
    return v[lo] + (v[hi] - v[lo]) * (i - lo)


def accuracy(recs: list[dict], field: str, level: float) -> tuple[float, list[float]]:
    by_q = defaultdict(list)
    for r in recs:
        by_q[r["qid"]].append(1.0 if r.get(field) else 0.0)
    k, n = sum(sum(v) for v in by_q.values()), len(recs)
    if max(len(v) for v in by_q.values()) > 1:
        ci = clustered_ci([statistics.fmean(v) for v in by_q.values()], level)
    else:
        ci = wilson_ci(int(k), n, level)
    return k / n, list(ci)


def check_comparable(base: list[dict], trained: list[dict]) -> None:
    """Refuse (ValueError) unless both runs cover the same (qid, sample_idx, mode) keys, were
    scored with one rule, and agree on SAME_FIELDS key by key. Used by compare_trajectories too."""
    key = lambda r: (r["qid"], r["sample_idx"], r["mode"])   # noqa: E731
    kb, kt = {key(r): r for r in base}, {key(r): r for r in trained}
    if kb.keys() != kt.keys():
        raise ValueError(f"the runs cover different generations: {len(kb.keys() - kt.keys())} only in the "
                         f"baseline, {len(kt.keys() - kb.keys())} only in the trained run")
    rules = {r.get("scoring_rule_version") for r in base} | {r.get("scoring_rule_version") for r in trained}
    if len(rules) != 1:
        raise ValueError(f"the runs were scored with different rules: {sorted(map(str, rules))}")
    for f in SAME_FIELDS:
        absent = sum(f not in r for r in (*kb.values(), *kt.values()))
        if absent:   # missing in both runs is not "equal": it was never checked
            raise ValueError(f"{absent} records have no {f!r}: the runs cannot be shown to be comparable")
        bad = [k for k in kb if kb[k][f] != kt[k][f]]
        if bad:
            raise ValueError(f"the runs differ in {f!r} for {len(bad)} generations (e.g. {bad[0]}): "
                             "different model, prompts, template, sampling or options")


def mode_stats(recs: list[dict], level: float) -> dict:
    # A failed generation has no length (None): left out of the token columns, as in src/score.py.
    # None = no generation to measure (shown as n/a; NaN would also be invalid JSON).
    toks = [r["n_output_tokens"] for r in recs if r["n_output_tokens"] is not None]
    acc, ci = accuracy(recs, "correct", level)
    acc_l, ci_l = accuracy(recs, "lenient_correct", level)
    correct_toks = [r["n_output_tokens"] for r in recs if r["correct"] and r["n_output_tokens"] is not None]
    return {"n": len(recs), "accuracy": acc, "ci": ci, "accuracy_lenient": acc_l, "ci_lenient": ci_l,
            "truncation_rate": sum(bool(r["truncated"]) for r in recs) / len(recs),
            "tokens_median": statistics.median(toks) if toks else None,
            "tokens_p90": percentile(toks, P90) if toks else None,
            "tokens_mean": statistics.fmean(toks) if toks else None,
            "tokens_median_correct": statistics.median(correct_toks) if correct_toks else None}


def compare(base: list[dict], trained: list[dict], modes: list[str], level: float) -> dict:
    check_comparable(base, trained)
    out = {}
    for m in modes:
        if not any(r["mode"] == m for r in base):   # the keys are equal, so the trained run has none either
            raise ValueError(f"neither run has generations for mode {m!r}")
        b = mode_stats([r for r in base if r["mode"] == m], level)
        t = mode_stats([r for r in trained if r["mode"] == m], level)
        out[m] = {"baseline": b, "trained": t,
                  "change": {k: None if b[k] is None or t[k] is None else t[k] - b[k]
                             for k in b if not isinstance(b[k], list)}}
    return out


def markdown(res: dict, names: tuple[str, str]) -> str:
    pct = lambda x: f"{100 * x:.1f}%"                         # noqa: E731
    ci = lambda c: f"[{100 * c[0]:.1f}, {100 * c[1]:.1f}]"    # noqa: E731
    num = lambda x, spec=",.0f": "n/a" if x is None else format(x, spec)   # noqa: E731
    lines = [f"Baseline = `{names[0]}`, trained = `{names[1]}`. Change = trained minus baseline "
             "(accuracy in percentage points).", "",
             "| Mode | Run | Accuracy (v3) [95% CI] | Accuracy (lenient) [95% CI] | Truncated | Median tokens | p90 tokens | Mean tokens | Median tokens, correct |",
             "|---|---|---|---|---|---|---|---|---|"]
    for m, r in res.items():
        for label, s in (("baseline", r["baseline"]), ("trained", r["trained"])):
            lines.append(f"| {m} | {label} | {pct(s['accuracy'])} {ci(s['ci'])} | {pct(s['accuracy_lenient'])} "
                         f"{ci(s['ci_lenient'])} | {pct(s['truncation_rate'])} | {num(s['tokens_median'])} | "
                         f"{num(s['tokens_p90'])} | {num(s['tokens_mean'])} | {num(s['tokens_median_correct'])} |")
        c = r["change"]
        lines.append(f"| {m} | **change** | {100 * c['accuracy']:+.1f} pp | {100 * c['accuracy_lenient']:+.1f} pp | "
                     f"{100 * c['truncation_rate']:+.1f} pp | {num(c['tokens_median'], '+,.0f')} | {num(c['tokens_p90'], '+,.0f')} | "
                     f"{num(c['tokens_mean'], '+,.0f')} | {num(c['tokens_median_correct'], '+,.0f')} |")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("baseline", help="runs/control_4b_v2")
    ap.add_argument("trained", help="runs/eval_<run>_step<N>")
    ap.add_argument("--config", default=None)
    ap.add_argument("--json", action="store_true")
    a = ap.parse_args(argv)
    cfg = load_config(a.config) if a.config else load_config()
    try:
        res = compare(load_scored(Path(a.baseline)), load_scored(Path(a.trained)), cfg["prompt"]["modes"],
                      cfg["scoring"]["ci_level"])
    except ValueError as e:
        sys.exit(f"[compare_runs] refused: {e}")
    print(json.dumps(res, indent=2) if a.json else markdown(res, (Path(a.baseline).name, Path(a.trained).name)))


if __name__ == "__main__":
    main()
