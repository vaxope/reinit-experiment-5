# Official evaluators, copied so scores are computed by the benchmarks' own code

| Folder | Source | Licence | Changes |
|---|---|---|---|
| `ifeval/` | google-research/google-research `instruction_following_eval/` @ `e6890f85757dd84e27ca6df2dd30651dafad28e0` | Apache 2.0 | import paths; standard `logging`; `immutabledict` import replaced by a plain dict; `punkt_tab` instead of the pickled `punkt` (current nltk refuses pickles) |
| `open_instruct/if_functions.py` | allenai/open-instruct `open_instruct/if_functions.py` @ `aac3b8f19a81fe95aada455d9c01145bf709cd39` (sha256 `9a0912f3…`) | Apache 2.0 | none |
| `livecodebench/testing_util.py` | LiveCodeBench/LiveCodeBench `lcb_runner/evaluation/testing_util.py` @ `28fef95ea8c9f7a547c8329f2cd3d32b92c1fa24` | MIT | unused `numpy` import removed |

Used only by `src/benchmark_score.py` (IFEval; RLVR-IFeval training questions, whose ground truth names these open-instruct functions) and `src/lcb_exec.py` (LiveCodeBench).
