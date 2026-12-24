# Reinitialized-thinking training, run v4: overview for review

Status 2026-12-23: code committed (`a8a9c7d`), job about to be submitted on DeltaAI. Nothing in this
note has been measured on the trained model yet; the control numbers are from the finished control run.

## 1. What we are testing

Qwen3.5-4B (`Qwen/Qwen3.5-4B` @ `851bf6e8`) can answer in three ways, all built by hand in
`src/prompts.py` (SGLang never applies the chat template):

| Mode | How the answer starts | What the model writes |
|---|---|---|
| `think` | thinking on (`<think>` open) | hidden reasoning, `</think>`, answer |
| `default` | thinking off (empty `<think></think>`) | visible reasoning, answer |
| `reinit` | thinking off + our own open `<analysis>` tag, plus a system persona | a 3-step analysis, `</analysis>`, answer |

"Reinitialized thinking" = the `reinit` mode: structured, shorter reasoning in plain text instead of the
model's built-in thinking. The question is whether RL training on the reinit format makes it as accurate
as `think` while using far fewer tokens. Only `reinit` is trained.

## 2. Benchmarks (evaluation only, never trained on)

| Benchmark | Questions × samples | Scoring |
|---|---|---|
| GPQA Diamond | 198 × 4 | last `"answer": "X"` field (rule `last_answer_field_v3`); a lenient reading reported beside it |
| AIME 2025 | 30 × 4 | last `\boxed{}` integer |
| IFEval | 541 × 1 | official instruction checks (strict) |
| LiveCodeBench (test6) | 175 × 1 | official tests, run in a sandbox container |
| AA-LCR v1.1 | 100 × 1 | exact match, then an LLM judge |

Every mode uses the same sampling: temperature 1.0, top-p 0.95, top-k 20, no penalties, up to 81,920
new tokens. A truncated answer counts as wrong.

### Baseline: untrained 4B (`control_4b_v3`, full run)

| | think | default | reinit |
|---|---|---|---|
| GPQA accuracy (mean tokens) | 76.1% (8,398) | 66.4% (3,169) | 68.4% (4,110) |
| AIME 2025 | 76.7% (35,620) | 47.5% (11,947) | 50.0% (8,260) |
| IFEval | 88.7% | 73.9% | 59.7% |
| LiveCodeBench | 54.3% | 41.7% | 44.0% |
| AA-LCR (judged) | 65% | 47% | 50% |

Observed reinit problems the training should fix:
- **Format:** on IFEval, 410 of 541 reinit answers close `</analysis>` more than once. On GPQA, 67
  answers reopened `<analysis>`, and those were right 42% of the time vs 71% for the rest.
- **Length:** reinit answers under 2,000 tokens were 84% accurate on GPQA; long ones mostly loop.

## 3. Prompts

All prompts were frozen on 2026-12-19 (`PROMPT_HASH` `fd5cc7f4ce52ab10`; one hash per benchmark in
`src/benchmark_prompts.py`). Each prompt has three synthetic worked examples (none taken from a test set).

- **think / default:** a task line, "Reason step by step, and try to keep your entire reasoning under
  1,000 tokens", the examples, the question, then Qwen's answer instruction.
- **reinit:** a domain persona in the system turn (e.g. "PhD-level expert in physics, chemistry, and
  biology"). The user turn asks the model to continue inside the already open `<analysis>` block in three
  steps: Deconstruct, Derivation, Verification. It should keep the analysis under 1,000 tokens, write
  `</analysis>` exactly once, then give only the answer. Each benchmark has its own version of the three
  steps: math asks for exact arithmetic and an independent check; IFEval asks to list every constraint
  and plan the response.

Full text: `src/prompts.py` (GPQA / SuperGPQA) and `src/benchmark_prompts.py` (the other four).
`python3 -m src.data --show 2` prints exact GPQA inputs.

## 4. Training data (equal thirds)

| Set | Questions | Scored with | Overlap removed |
|---|---|---|---|
| SuperGPQA (physics, chemistry, biology; 4 options) | 5,433 train + 300 validation | GPQA's answer rule | GPQA Diamond (exact, 13-gram, answer text) |
| DAPO-Math-17K (deduplicated, integer answers 0–999) | 14,323 | AIME's `\boxed{}` rule | AIME 2025 (13-gram): 351 dropped |
| RLVR-IFeval | 14,678 | open-instruct's checks (`src/third_party/open_instruct`) | IFEval (13-gram): 15 dropped |

- Every question gets the **reinit** prompt of its kind: SuperGPQA uses the GPQA prompt, math uses the
  AIME prompt, instructions use the IFEval prompt.
- The file is interleaved SuperGPQA, math, instruction, and so on, with slime's shuffle off. That gives
  exact thirds for the first 16,299 lines, and the 100-step run reads only a few thousand of them.
- 277 RLVR-IFeval prompts longer than 2,560 tokens were dropped.
- **Validation is SuperGPQA only.** It picks the checkpoint, so GPQA is never used for any choice.
- Code: `src/train_data.py`, `src/train_extra.py` (`configs/train_extra.toml`) → `src/train_prep.py`.

## 5. Training method

**Algorithm: DAPO** (Yu et al. 2025) via slime, Megatron for training and SGLang for generating:

| Setting | Value | Why |
|---|---|---|
| Answers per question × questions per step | 32 × 8 = 256 | 32 answers per question gives a stable group baseline |
| Updates per step | 4 of 64 answers | updates 2–4 are clipped against the pre-step policy, so DAPO's clip actually acts |
| Clip (low / high) | 0.2 / 0.28 | DAPO "clip-higher", keeps exploration |
| Loss | token-level | DAPO; long answers are not underweighted |
| KL penalty | none | DAPO |
| Dynamic sampling | keep only groups with both right and wrong answers; 16 questions per sampling round | groups that are all right or all wrong carry no signal |
| Learning rate | 1e-6 constant, Adam | as Experiment-3 |
| Answer cap (training) | 8,192 tokens | evaluation keeps 81,920 |
| Reward | 1 if correct, else 0 | |
| Overlong penalty | 0 up to 2,048 tokens, falling linearly to −1 at 8,192 | pushes answers shorter without punishing the requested ~1,000 |
| Format rule | a right answer with a second `</analysis>` or a reopened `<analysis>` gets 0 | targets the format failures in section 2 |
| Steps | 100; validate and save every 20 | 5 checkpoints, about 300 GB |

**Hardware:** one GH200 node with 4 GPUs. 2 GPUs generate (SGLang), 2 GPUs train (Megatron, tensor
parallel 2). They take turns every step; the run is fully on-policy. Each pair is idle while the other
works; a 3+1 split may be faster but is untested.

**One job does everything:** a held node runs the setup check, a 2-step smoke run (tests the weight push,
memory at full length and the new code), the 100-step training, the choice of the best checkpoint on
SuperGPQA validation, and the evaluation of that checkpoint on all five benchmarks, compared with the
control. The hold is 34 h (at most 136 GPU-hours).

## 6. What to review

1. **Format rule:** is 0 for a right answer with a broken format too harsh? The other option is a
   smaller deduction.
2. **Length:** answers between 1,000 and 2,048 tokens get no penalty, and the penalty counts the whole
   output. On IFEval that includes the response itself.
3. **Truncated answers** count in the loss with reward −1. DAPO's paper masks them out instead; we did
   not.
4. **Mix:** equal thirds, while GPQA is the main benchmark. Is a third of SuperGPQA enough?
5. **Prompt examples:** a DeepSeek audit said two reinit examples may encourage reopening
   `<analysis>`. The prompts are frozen for this run.
6. **Checkpoint choice** uses SuperGPQA validation only, so math and instruction skill is not part of
   the choice.

## 7. What gets measured

- **During training** (`python3 -m src.train_report runs/<run>/rollouts`): per step, the reward,
  accuracy, truncation, median and p90 tokens and the format-ok rate. A separate table gives each
  dataset per 20 steps.
- **After training:** `runs/eval_*` for all five benchmarks, with `compare_with_control_4b_v3*.md`
  (accuracy with confidence intervals, tokens, truncation, trajectory changes).
