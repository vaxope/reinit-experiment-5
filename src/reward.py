"""Reward for DAPO training, plus the per-rollout log. Called by slime for every answer.

Purpose : score one generated answer exactly as evaluation scores it, and record it.
            reward = [reward] correct (1.0)   if rule v3 (src/extract.extract_answer) finds the
                                              gold letter AND the answer was not cut off;
                     [reward] incorrect (0.0) otherwise: wrong letter, no answer, <analysis>
                                              never closed, or cut off at the response limit.
          No partial credit (user, 2026-11-15). Format rule ([reward] format_rule, user 2026-12-23):
          "single_analysis_block" = in reinit mode an answer is correct only if it closes </analysis>
          exactly once and writes no further <analysis>; otherwise it gets the incorrect reward
          (logged as format_ok = false). The evaluation keeps the control's rules. The lenient reading
          (any_answer_lenient_v1) is recorded beside it as a diagnostic, never rewarded.
          DAPO overlong shaping ([overlong], added 2026-11-24; slime has no flag for it): with
          mode "soft_punish", a length penalty is ADDED to that correctness reward:
            length <= L - B      -> 0
            L - B < length <= L  -> penalty_factor * ((L - B) - length) / B   (0 down to -factor)
          (L = [rollout] max_response_len, B = [overlong] buffer_len). The log keeps both parts
          (correctness_reward, overlong_penalty), so accuracy is always readable from it.
Log     : every scored answer is appended, BEFORE slime uses the reward (Rule 4), to
          $GAR_ROLLOUT_LOG_DIR/rollouts_<host>_<pid>.jsonl: question id, step, group, split
          (train/eval), the answer text and its token ids, status, letters, reward. The viewer
          and the analysis scripts read these. A logging failure stops the run (never dropped).
Inputs  : a slime Sample (sample.response, .label, .status, .metadata, .tokens, ...).
          Config: $GAR_TRAIN_CONFIG (default configs/train_reinit.toml).
Other benchmarks' answer formats (added 2026-12-19): a training question whose metadata has
          "benchmark" (aime, ifeval, livecodebench, aa_lcr) plus "fields", "gold" and "check"
          (src/benchmarks.py's item) is scored by src/benchmark_score.grade, the same code that scores
          the evaluation runs; everything above (penalty, truncation, log) is unchanged. No training
          data of that kind exists yet, and the benchmarks themselves must never be trained on.
          aa_lcr: exact match only (no LLM judge in the training loop). livecodebench runs
          model-written code ON THE TRAINING NODE, with process limits but without the evaluation's
          container, so it needs $GAR_ALLOW_CODE_REWARD=1.
Pipeline: slime rollout -> src/slime_hooks.generate -> SGLang -> [reward] -> dynamic-sampling filter
          (groups whose rewards are all equal are dropped) -> group-normalised advantages.
          Wired in by src/train_args.py as --custom-rm-path src.reward.reward.
slime API: slime awaits `rm(args, sample)` (slime/rollout/rm_hub/__init__.py async_rm), so the
          entry point is async; with --group-rm it would pass a list, which is handled too.
"""
from __future__ import annotations

import asyncio
import json
import os
import socket
import time
from pathlib import Path

from src import benchmark_score, benchmarks, extract, lcb_exec
from src.train_args import DEFAULT_TRAIN_CONFIG, load_train_config
from src.train_data import load_train_config as load_data_config

# Options per training question: read from the data build's config, so the reward's letter range
# cannot drift from the data (audit 2026-12-09); train_args checks it equals the control's n_options.
N_OPTIONS = load_data_config()["options"]["n_options"]
_CFG = None


def config() -> dict:
    """The training config, loaded once per process; checks the rule matches the code."""
    global _CFG
    if _CFG is None:
        cfg = load_train_config(os.environ.get("GAR_TRAIN_CONFIG", DEFAULT_TRAIN_CONFIG))
        if cfg["reward"]["rule"] != extract.RULE_NAME:
            raise ValueError(f"[reward] rule {cfg['reward']['rule']!r} != src/extract.py {extract.RULE_NAME!r}")
        _CFG = cfg
    return _CFG


def status_name(sample) -> str:
    """slime's Sample.Status enum value as text ('completed', 'truncated', ...)."""
    s = getattr(sample, "status", None)
    return str(getattr(s, "value", s))


def overlong_penalty(n_tokens: int, cfg: dict) -> float:
    """DAPO's soft overlong punishment for an answer of n_tokens (0.0 when [overlong] mode is "none").
    Pure; L = [rollout] max_response_len, B = [overlong] buffer_len."""
    ov = cfg["overlong"]
    if ov["mode"] == "none":
        return 0.0
    if ov["mode"] != "soft_punish":
        raise ValueError(f"[overlong] mode {ov['mode']!r} unknown")
    limit, buf = cfg["rollout"]["max_response_len"], ov["buffer_len"]
    start = limit - buf                          # penalty starts after this many tokens
    if n_tokens <= start:
        return 0.0
    # slime stops at the limit, so n_tokens > limit should not happen; clamp to the full penalty
    return -ov["penalty_factor"] * min(n_tokens - start, buf) / buf


def score(response: str, label: str, mode: str, truncated: bool, cfg: dict, n_tokens: int = 0) -> dict:
    """Pure scoring: the reward and everything recorded about it."""
    v3 = extract.extract_answer(response, mode, N_OPTIONS)
    lenient = extract.extract_lenient(response, N_OPTIONS)
    correct = v3["letter"] is not None and v3["letter"] == label and not truncated
    base = cfg["reward"]["correct"] if correct else cfg["reward"]["incorrect"]
    penalty = overlong_penalty(n_tokens, cfg)
    return {
        "reward": base + penalty, "correctness_reward": base, "overlong_penalty": penalty,
        "correct": correct, "truncated": truncated,
        "extracted_answer": v3["letter"], "extraction_rule": v3["rule"],
        "analysis_closed": v3.get("analysis_closed"), "think_closed": v3.get("think_closed"),
        "lenient_answer": lenient["letter"],
        "lenient_correct": lenient["letter"] == label and not truncated,
    }


def score_benchmark(response: str, meta: dict, mode: str, truncated: bool, cfg: dict, n_tokens: int) -> dict:
    """score() for a question of another benchmark's kind; the same keys in the result."""
    name = meta["benchmark"]

    def run_code(code: str) -> dict:
        if os.environ.get("GAR_ALLOW_CODE_REWARD") != "1":
            raise RuntimeError("a livecodebench reward runs model-written code on this node; set GAR_ALLOW_CODE_REWARD=1")
        c = benchmarks.load_config()[name]
        return lcb_exec.run_answer(code, meta["check"], c["timeout_s"], c["memory_gb"])
    if truncated:
        g = {"correct": False, "lenient_correct": False, "extracted": None, "lenient": None, "rule": "truncated", "detail": {}}
    else:
        g = benchmark_score.grade(name, meta, response, mode, run_code)
    correct = bool(g["correct"])        # None = aa_lcr without an exact match
    base = cfg["reward"]["correct"] if correct else cfg["reward"]["incorrect"]
    penalty = overlong_penalty(n_tokens, cfg)
    parts = extract.split_output(response, mode)
    return {
        "reward": base + penalty, "correctness_reward": base, "overlong_penalty": penalty,
        "correct": correct, "truncated": truncated,
        "extracted_answer": g["extracted"], "extraction_rule": g["rule"], "reward_rule": f"{name}_v1",
        "analysis_closed": parts.get("analysis_closed"), "think_closed": parts.get("think_closed"),
        "lenient_answer": g["lenient"], "lenient_correct": bool(g["lenient_correct"]),
    }


def format_ok(response: str, mode: str, rule: str) -> bool:
    """[reward] format_rule. The prompt prefix opens <analysis>, so the response itself must contain
    exactly one </analysis> and no <analysis>. Pure."""
    if rule == "none" or mode != "reinit":
        return True
    if rule != "single_analysis_block":
        raise ValueError(f"[reward] format_rule {rule!r} unknown")
    return response.count("</analysis>") == 1 and "<analysis>" not in response


def log_record(sample, result: dict, mode: str) -> dict:
    meta = sample.metadata if isinstance(getattr(sample, "metadata", None), dict) else {}
    n = int(getattr(sample, "response_length", 0) or 0)
    tokens = list(getattr(sample, "tokens", None) or [])
    return {
        "time": time.time(), "rollout_id": getattr(sample, "rollout_id", None),
        "index": getattr(sample, "index", None), "group_index": getattr(sample, "group_index", None),
        "split": meta.get("_split", "train"), "qid": meta.get("qid"), "prompt_mode": mode,
        "dataset": meta.get("dataset", "supergpqa"),
        "gold": sample.label, "status": status_name(sample), "n_output_tokens": n,
        "output_text": sample.response, "output_token_ids": tokens[-n:] if n else [],
        "weight_versions": list(getattr(sample, "weight_versions", None) or []),
        "reward_rule": config()["reward"]["rule"], **result,
    }


def write_log(rec: dict) -> None:
    log_dir = os.environ.get("GAR_ROLLOUT_LOG_DIR")
    if not log_dir:
        raise RuntimeError("GAR_ROLLOUT_LOG_DIR is not set: every rollout must be logged (Rule 4)")
    path = Path(log_dir) / f"rollouts_{socket.gethostname()}_{os.getpid()}.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:   # one process appends to its own file
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")


async def reward_one(sample) -> float:
    cfg = config()
    meta = sample.metadata if isinstance(getattr(sample, "metadata", None), dict) else {}
    mode = meta.get("prompt_mode", cfg["data"]["prompt_mode"])
    n_tokens = int(getattr(sample, "response_length", 0) or 0)
    # Also by length, so a cut-off answer is never rewarded as correct if slime's status text for it
    # is not exactly "truncated" (unverified outside slime; audit 2026-12-09).
    truncated = status_name(sample) == "truncated" or n_tokens >= cfg["rollout"]["max_response_len"]
    if meta.get("benchmark"):   # in a thread: a code answer may run for minutes, and slime awaits here
        result = await asyncio.to_thread(score_benchmark, sample.response or "", meta, mode, truncated, cfg, n_tokens)
    else:
        result = score(sample.response or "", sample.label, mode, truncated, cfg, n_tokens)
    result["format_ok"] = format_ok(sample.response or "", mode, cfg["reward"]["format_rule"])
    if result["correct"] and not result["format_ok"]:   # right answer, broken format: not rewarded
        result.update(correct=False, correctness_reward=cfg["reward"]["incorrect"],
                      reward=cfg["reward"]["incorrect"] + result["overlong_penalty"])
    write_log(log_record(sample, result, mode))
    # Correctness for the DAPO dynamic-sampling filter (src/dapo_filters.py), on the Sample object
    # itself: the filter must decide on right/wrong, not on the reward (which has the overlong
    # penalty in it). An attribute, not metadata: a group's answers may share one metadata dict.
    sample.gar_correct = result["correct"]
    return result["reward"]


async def reward(args, sample, **kwargs):
    """slime's custom reward entry point (--custom-rm-path src.reward.reward)."""
    if isinstance(sample, list):
        return list(await asyncio.gather(*(reward_one(s) for s in sample)))
    return await reward_one(sample)
