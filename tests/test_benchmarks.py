"""Tests for the AIME / IFEval / LiveCodeBench / AA-LCR pipeline: src/benchmarks.py,
src/benchmark_score.py, src/lcb_exec.py, src/judge_lcr.py, generate.py --benchmark and the reward.

All questions are synthetic (no benchmark items). Skipped where something is missing: the end-to-end
test needs transformers, the IFEval test its packages (src.benchmarks --install-deps), and the test
that runs programs needs Linux (it runs on DeltaAI in setup.sh).
"""
import asyncio
import base64
import json
import os
import pickle
import sys
import tempfile
import threading
import zlib
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from src import benchmark_score as bs, benchmarks, judge_lcr, lcb_exec  # noqa: E402

AIME = {"qid": "aime_x", "fields": {"question": "2+2?"}, "gold": "4", "check": None}
LCR = {"qid": "lcr_x", "fields": {"documents_text": "BEGIN DOCUMENT 1:\na\u2028b\x85c\nEND DOCUMENT 1", "question": "Which?"},
       "gold": "Twelve percent", "check": None}
STDIN = {"inputs": ["3\n", "5\n"], "outputs": ["6\n", "10\n"], "fn_name": None}


def test_aime_boxed_integers():
    for text, want in ((r"\boxed{046}", "46"), (r"a \boxed{1} b \boxed{m+n = 1{,}041}", "1041"), (r"\boxed{\text{73}}", "73"),
                       (r"\boxed{336^\circ}", "336"), (r"\boxed{\frac{1}{2}}", None), (r"\boxed{12 or 13}", None),
                       (r"\boxed{5", None), (r"\boxed{1,2}", None), (r"\boxed{5 10}", None), (r"\boxed{1,041}", "1041"), ("46", None)):
        assert bs.aime_integer(bs.last_boxed(text)) == want, text


def test_only_the_visible_answer_counts():
    g = lambda out, mode: bs.grade("aime", AIME, out, mode)
    assert g(r"x </think> \boxed{4}<|im_end|>", "think")["correct"]
    unclosed = g(r"x \boxed{4}", "reinit")      # <analysis> never closed: no answer, but lenient finds it
    assert (unclosed["correct"], unclosed["rule"], unclosed["lenient_correct"]) == (False, "no_answer", True)
    assert not g(r"\boxed{4} </analysis> \boxed{5}", "reinit")["correct"]


def test_truncated_and_failed_generations_are_wrong():
    cfg = {"scoring": {}}
    rec = {"output_text": r"\boxed{4}", "mode": "default", "finish_reason": "stop", "error": None}
    assert bs.score_record(rec, "aime", AIME, cfg)["outcome"] == "correct"
    assert bs.score_record({**rec, "finish_reason": "length"}, "aime", AIME, cfg)["outcome"] == "truncated"
    assert bs.score_record({**rec, "error": "boom", "output_text": None}, "aime", AIME, cfg)["outcome"] == "error"


def test_code_extraction_takes_the_last_block():
    assert bs.extract_code("```python\na\n```\ntext\n```python\nb\nc\n```") == "b\nc"
    assert bs.extract_code("no code") == bs.extract_code("```python\nunclosed") == ""


def test_private_tests_refuse_anything_but_text():
    pack = lambda obj: base64.b64encode(zlib.compress(pickle.dumps(obj))).decode()
    row = {"public_test_cases": '[{"input": "1", "output": "2"}]', "metadata": '{"func_name": "f"}',
           "private_test_cases": pack('[{"input": "3", "output": "4"}]')}
    assert benchmarks.lcb_tests(row) == {"inputs": ["1", "3"], "outputs": ["2", "4"], "fn_name": "f"}
    try:
        benchmarks.lcb_tests({**row, "private_test_cases": pack(os.system)})
    except pickle.UnpicklingError:
        return
    raise AssertionError("a pickled function was accepted")


def test_ifeval_official_checks():
    if not (ROOT / benchmarks.load_config()["general"]["deps_dir"]).exists():
        return "SKIP: IFEval packages not installed (python3 -m src.benchmarks --install-deps)"
    check = {"instruction_id_list": ["punctuation:no_comma", "length_constraints:number_sentences"],
             "kwargs": [{}, {"relation": "at least", "num_sentences": 2}]}
    item = {"fields": {"question": "Write two sentences without commas."}, "gold": None, "check": check}
    g = bs.grade("ifeval", item, "One sentence. Two sentences.", "default")
    assert g["correct"] and g["detail"]["followed"] == [True, True]
    g = bs.grade("ifeval", item, "Sure, here:\nOne sentence. Two sentences.", "default")
    assert not g["correct"] and g["lenient_correct"]        # loose drops the first line


def test_nltk_data_made_private():
    if os.name != "posix":
        return "SKIP needs POSIX file modes"
    with tempfile.TemporaryDirectory() as d:
        top = Path(d) / "nltk_data"; (top / "t").mkdir(parents=True); (top / "t" / "f").write_text("x")
        for p in (top, top / "t", top / "t" / "f"):
            p.chmod(0o777)
        benchmarks.make_private(top)
        assert all(not (p.stat().st_mode & 0o022) for p in (top, top / "t", top / "t" / "f"))


def test_aa_lcr_exact_match_then_judge():
    g = lambda out, verdict=None: bs.grade("aa_lcr", LCR, out, "default", verdict=verdict)["correct"]
    assert g("Work.\n**Final answer: twelve  percent.**") is True
    assert g("Final answer: 12%") is None and g("Final answer: 12%", "CORRECT") is True
    assert g("Final answer: 12%", "INCORRECT") is False and g("") is False
    assert judge_lcr.parse_verdict('```json\n{"Verdict": "correct"}\n```') == "CORRECT"
    for bad in ('{"verdict": "maybe"}', "CORRECT"):
        try:
            judge_lcr.parse_verdict(bad)
        except ValueError:
            continue
        raise AssertionError(bad)


def test_programs_run_in_a_limited_process():
    if sys.platform != "linux":
        return "SKIP: needs Linux (SIGALRM, resource limits)"
    run = lambda code, tests=STDIN: lcb_exec.run_answer(code, tests, 2, 1)
    assert run("print(2 * int(input()))")["passed"]
    assert run("if __name__ == '__main__':\n    print(2 * int(input()))")["passed"]
    assert not run("print(6)")["passed"]                       # right on the first test only
    assert "Time Limit" in run("while True: pass")["detail"]
    for bad in ("import sys; sys.exit(0)", "x = 'a' * 10**10", "syntax error", "import os; os._exit(0)"):
        assert not run(bad)["passed"], bad
    fn = {"inputs": ["[1, 2]\n3"], "outputs": ["[4, 5]"], "fn_name": "add"}
    assert run("class Solution:\n    def add(self, xs, k):\n        return tuple(x + k for x in xs)", fn)["passed"]
    os.environ["GAR_TEST_SECRET"] = "s"     # the caller's environment must not reach the program
    leak = "import os\nprint(2 * int(input()) if 'GAR_TEST_SECRET' not in os.environ else 0)"
    assert run(leak)["passed"]


def test_reward_uses_the_same_scorer():
    from src import reward
    with tempfile.TemporaryDirectory() as tmp:
        os.environ["GAR_ROLLOUT_LOG_DIR"] = tmp
        def give(meta, text, n=100):
            s = SimpleNamespace(response=text, label=None, status="completed", response_length=n, tokens=[0] * n,
                                metadata={"prompt_mode": "reinit", **meta})
            return asyncio.run(reward.reward(None, s)), s.gar_correct
        aime = {"benchmark": "aime", **AIME}
        assert give(aime, r"a</analysis>\boxed{4}") == (1.0, True)
        assert give(aime, r"a</analysis>\boxed{5}") == (0.0, False)
        assert give(aime, r"a</analysis>\boxed{4}", 8192) == (-1.0, False)      # cut off: wrong + full penalty
        assert give({"benchmark": "aa_lcr", **LCR}, "a</analysis>Final answer: 12%") == (0.0, False)   # no judge in training
        os.environ.pop("GAR_ALLOW_CODE_REWARD", None)
        try:
            give({"benchmark": "livecodebench", "fields": {}, "gold": None, "check": STDIN}, "a</analysis>\n```python\nx\n```")
        except RuntimeError as e:
            assert "GAR_ALLOW_CODE_REWARD" in str(e)
        else:
            raise AssertionError("model-written code ran without permission")
        log = [json.loads(l) for p in Path(tmp).glob("*.jsonl") for l in p.read_text(encoding="utf-8").splitlines()]
        assert [r["reward_rule"] for r in log] == ["aime_v1"] * 3 + ["aa_lcr_v1"]


class _Judge(BaseHTTPRequestHandler):
    seen = []

    def log_message(self, *a):
        pass

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        _Judge.seen.append(body["messages"][1]["content"])
        reply = json.dumps({"choices": [{"message": {"content": '{"verdict": "CORRECT"}'}}]}).encode()
        self.send_response(200)
        self.send_header("Content-Length", str(len(reply)))
        self.end_headers()
        self.wfile.write(reply)


def test_generate_check_score_and_judge_end_to_end():
    from tests.test_generate import FakeServer, _have_transformers
    if not _have_transformers():
        return "SKIP: transformers not installed"
    from src import check_run, generate
    load_items, load_config, data_path = benchmarks.load_items, benchmarks.load_config, benchmarks.data_path
    with tempfile.TemporaryDirectory() as tmp, FakeServer() as srv:
        judge = HTTPServer(("127.0.0.1", 0), _Judge)
        threading.Thread(target=judge.serve_forever, daemon=True).start()
        files = {"aime": Path(tmp) / "aime.jsonl", "aa_lcr": Path(tmp) / "lcr.jsonl"}
        for name, item in (("aime", AIME), ("aa_lcr", LCR)):
            files[name].write_text(json.dumps(item, ensure_ascii=False) + "\n", encoding="utf-8")
        (Path(tmp) / "key").write_text("k")
        cfg = load_config()
        cfg["aa_lcr"] |= {"judge_url": f"http://127.0.0.1:{judge.server_port}/", "judge_key_file": str(Path(tmp) / "key")}
        benchmarks.data_path = lambda name, cfg: files[name]
        benchmarks.load_items = lambda name, cfg=None, path=None: load_items(name, cfg, files[name])
        benchmarks.load_config = lambda: cfg
        try:
            for name in files:
                assert generate.main(["--run-id", "smoke_b", "--benchmark", name, "--samples", "1", "--max-new-tokens", "4096",
                                      "--server-url", srv.url, "--runs-dir", tmp]) == 0
                run_dir = Path(tmp) / f"smoke_b_{name}"
                try:    # a resumed run must not mix two question files
                    generate.check_run_dir(run_dir, generate.load_config(), None,
                                           generate.benchmark_prompts.PROMPT_HASHES[name], "other")
                    raise AssertionError("another question file was accepted")
                except SystemExit as e:
                    assert "question file" in str(e)
                assert check_run.main([str(run_dir)]) == 0, name
                assert bs.main([str(run_dir)]) == 0
                s = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
                assert s["benchmark"] == name and [m["n_records"] for m in s["per_mode"].values()] == [1, 1, 1]
            assert [m["n_unjudged"] for m in s["per_mode"].values()] == [1, 1, 1]
            assert judge_lcr.main([str(run_dir)]) == 0 and len(_Judge.seen) == 3
            assert all("BEGIN DOCUMENT" not in x for x in _Judge.seen)      # documents are never sent
            assert judge_lcr.main([str(run_dir)]) == 0 and len(_Judge.seen) == 3    # nothing judged twice
            assert bs.main([str(run_dir), "--overwrite"]) == 0
            s = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
            assert [m["accuracy"] for m in s["per_mode"].values()] == [1.0, 1.0, 1.0]
        finally:
            benchmarks.load_items, benchmarks.load_config, benchmarks.data_path = load_items, load_config, data_path
            judge.shutdown()
