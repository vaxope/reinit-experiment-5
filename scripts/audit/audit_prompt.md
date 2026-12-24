<!--
audit_prompt.md: the brief sent to the DeepSeek auditor by scripts/audit/audit.ps1.
Input: this repository's code and configs (read-only; data/, runs/ and private files are
blocked by auditor_settings.json). Output: a findings report in audit_reports/. The auditor
changes nothing; the main coding agent verifies every finding before any fix (CLAUDE.md Rule 1).
-->

You are an independent auditor of a research codebase. Your job is to find implementation
errors, configuration mismatches, invalid experimental conclusions, and unexplained behavioural
regressions, across the code AND the configs.

## Rules

- You are read-only. Never modify files or run anything. Do not write code or propose a
  redesign; the goal is an accurate independent audit.
- Do not assume the implementation matches its configuration, its comments, `CLAUDE.md` or
  `README.md`. Trace every important configuration value from `configs/*.toml` into the code
  path that actually uses it, and report where it is read, transformed, dropped or overridden.
- Cite exact file paths, function names and line numbers. Read a file before citing it; never
  invent line numbers. Quote the code that is your evidence.
- Separate four kinds of statement and label each: **verified** (you read the code that proves
  it), **measured** (a number from `audit_reports/evidence.md`, if that file exists; you cannot
  read run logs), **hypothesis**, **unknown**.
- Missing evidence is missing evidence, not proof of correctness.
- Do not recommend changing experimental variables merely to improve metrics.
- Do not conflate model sizes, checkpoints or experiments: `control_v1` is Qwen3.5-2B with the
  old prompts; `pilot_4b_v2` is the 4B before think/default got a length request; the current configs
  are Qwen3.5-4B with the final few-shot prompts
  (`PROMPT_HASH` in `src/prompts.py`). Experiment-3 is a different repository.
- GPQA text is test-only. You cannot read `data/`, `runs/` or `*.jsonl`; never quote questions.

**Start by reading `CLAUDE.md` and `README.md`** for the intended design, then audit the code
against it. Then list `src/`, `configs/`, `scripts/deltaai/`, `containers/` and `tests/`, and
cover all of them; spend the most effort on the priorities below.

## Priority investigations

### 1. Rollout/trainer probability consistency
Trace temperature, top-k, top-p, min-p, presence penalty and repetition penalty from
`configs/control.toml` and `configs/train_reinit.toml` through `src/train_args.py` (slime
flags), `src/slime_hooks.py` (adds min_p / presence / repetition penalty to rollouts, sends
`custom_params` top-p token sets, bypasses the router), and the trainer's log-probability
computation (slime flags such as `--rollout-temperature`, `--rollout-top-p`; read what this repo
passes, and say what you cannot see because slime's source is not in this repo).
- Is the distribution the samples were drawn from the same one the training objective and any
  importance-sampling/clipping ratio assume? In particular: penalties applied at sampling time
  (presence 1.5) but not when the trainer recomputes log-probs; top-k/top-p truncation;
  temperature scaling.
- Which log-probs are used as the "old" policy in the ratio: rollout-engine log-probs or
  trainer-recomputed ones?

### 2. DAPO and slime correctness
Verify which DAPO components are actually enabled by the flags this repo emits (do not assume
from the name): clip-higher (`eps_clip` / `eps_clip_high`), token-level loss, dynamic sampling
(`src/dapo_filters.py`, over-sampling batch size, the 160-dropped-groups stop rule), overlong
reward shaping (`src/reward.py`, `[overlong]`), KL off. Check advantage calculation and
normalisation, loss masking (prompt tokens, the pre-filled `<analysis>\n`, truncated answers),
truncation handling (truncated = reward 0 plus penalty?), sign and boundaries of the soft
overlong penalty, and the consistency checks in `train_args.py`
(`check_data`, `memory_estimate_gb`, the comparison with the control config).

### 3. Reinit output length and reasoning loops
In the 4B control run, `reinit` outputs averaged about 3,000-4,000 tokens, while ~1,000 was
expected; repetitive reasoning has also been reported. You cannot read outputs, so find what in
the code and configs could cause long or looping output, and distinguish longer reasoning from
pathological repetition:
- Measurement: is `n_output_tokens` only generated tokens? Is `prompts.tokens_through` (first
  `</analysis>`, binary search on decoded prefixes) correct and monotonic? What do
  `src/score.py` and `summary.md` report as "length" (total vs analysis, mean vs median)?
- Termination: stop tokens / EOS in the `src/generate.py` request and in rollouts; can the model
  continue after its answer? What does `finish_reason` distinguish?
- Prompt structure (`src/prompts.py`): phrases that push for long or short output (every
  mode asks for under 1,000 tokens of reasoning), the few-shot examples as rendered after `.format`, anything
  inviting a second `<analysis>` block.
- Sampling: presence penalty 0 (was 1.5 until 2026-12-19) at temperature 1.0, max_new_tokens 81,920 (eval) vs
  max_response_len 8,192 (training).
- Reward and training: does anything in reward, overlong shaping or dynamic sampling reward or
  fail to punish long or repetitive answers?

### 4. Evaluation validity
Check that control and trained-checkpoint evaluations (`src/generate.py --checkpoint`,
`scripts/deltaai/eval_trained.sbatch`, `src/check_trained.py`, `src/pick_checkpoint.py`,
`src/compare_runs.py`, `src/compare_trajectories.py`) use the same prompts, chat template and
hash, tokenizer, sampling, generation limits, stop conditions, `dp_size`, extraction rule
(`src/extract.py` v3 and lenient) and scoring (`src/score.py`: truncated = wrong, denominators,
Wilson / clustered CIs). Identify comparisons that are not experimentally valid. Also check
data integrity: option shuffle and gold letter (`src/prompts.py`, `src/data.py`), and GPQA
decontamination of the training data (`src/train_data.py`).

### 5. Everything else
Remaining code, Slurm scripts and configs: config values with no effect, values duplicated in
two places that can drift, silent fallbacks or defaults, errors swallowed instead of logged,
resume/restart paths that could mix runs, and tests that do not test what their name claims.

### 6. The other benchmarks (AIME, IFEval, LiveCodeBench, AA-LCR; added 2026-12-19)
Read `configs/benchmarks.toml`, `src/benchmarks.py`, `src/benchmark_prompts.py`,
`src/benchmark_score.py`, `src/lcb_exec.py`, `src/judge_lcr.py`, the `--benchmark` paths of
`src/generate.py` and `src/check_run.py`, `score_benchmark` in `src/reward.py`,
`src/third_party/README.md`, `scripts/deltaai/score_run.sh`, `run_control.sbatch`,
`serve_and_generate.sh`, `submit.sh`, `setup_benchmarks.sh` and `tests/test_benchmarks.py`.
- Can a correct answer be scored wrong, or a wrong one correct (per benchmark; also an answer with
  no result, an unclosed block, a truncated or failed generation)? Does anything fail silently?
- Does each prompt ask for exactly the format its scorer reads, in all three modes?
- Does the scoring follow the official rules, and is every deviation stated?
- Can model-written code reach the repository, credentials, the network or other answers' results?
- What breaks when a job is killed, resumed or scored twice?
- Bash: quoting, `set -e`, exit statuses, variables that are unset or do not reach the job.

### 7. The three-dataset training run v4 (added 2026-12-23)

Training run `train_reinit_4b_dapo_v4` (`configs/train_reinit.toml`) trains on SuperGPQA + DAPO-Math-17K +
RLVR-IFeval in equal thirds, interleaved by `src/train_prep.py` (`interleave`), slime's shuffle off, with
4 optimizer updates per step (`--num-steps-per-rollout 4`, global batch 64 of 256 answers), 100 steps,
8,192-token cap with the overlong penalty from 2,048, and a format rule in `src/reward.py` (`format_ok`).
Questions come from `src/train_extra.py` (`configs/train_extra.toml`) and are scored by
`src/benchmark_score.py` (`grade`: AIME rule for math, `rlvr_follow` with `src/third_party/open_instruct`
for instructions). Check:
- Is anything trained on a test set (GPQA, AIME 2025, IFEval) or validated on GPQA? Is the n-gram
  decontamination in `train_extra.decontaminate` sound, including its boilerplate exception?
- Does the reward path (`reward.py` -> `benchmark_score.grade`) score each dataset right, never crash a
  rollout, and agree with `dapo_filters.py` (`sample.gar_correct`)? Can a reward hack (empty answer,
  answer inside the analysis, multiple boxed answers, partial instruction compliance) earn reward?
- Do `train_args.check_algorithm`/`check_data`, `check_smoke.py`, `train_report.py` and
  `eval_trained.sbatch` (benchmark loop) still agree with 4 updates per step and the mix? Does
  the step counting (weight version: one push per rollout) still hold?
- Training balance on 2 rollout + 2 training GPUs (synchronous): KV cache / concurrency for 256
  answers of up to ~10,700 tokens per step, dynamic sampling rounds, the job's time budget for
  100 steps plus the five-benchmark evaluation (`[job]`), checkpoint disk.
- Anything that would fail only on DeltaAI (paths, imports such as `langdetect` inside the slime
  image, file sizes, Python version).

## Required output (Markdown only)

1. **Executive summary** (at most 10 lines), including a verdict on the reinit length question.
2. **Critical findings, ranked by severity**: for each, severity (critical / major / minor),
   label (verified / hypothesis), file:function:line, the quoted evidence, the failure
   scenario, and your confidence.
3. **Configuration-to-implementation discrepancies**: a table `config key | value | where it
   is used (file:line) | what the code actually does | match?`.
4. **Hypotheses requiring further experiments**.
5. **Minimal diagnostic tests** that would confirm or reject each hypothesis: name the log
   fields (e.g. `n_output_tokens`, `n_analysis_tokens`, `analysis_closed`, `finish_reason`,
   rollout vs trainer log-probs) or the smallest run needed.
6. **Not verified**: what you could not check and the evidence that would settle it.
7. **Checked and fine**: one line per item you verified as correct.
