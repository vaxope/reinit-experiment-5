"""Unit tests for src/score.py (component 7). Run: python3 tests/run_all.py"""
import json
import math
import tempfile
from pathlib import Path

from src import score
from src.config import load_config
from tests.fake_run import make_record, make_run
import random

CFG = load_config()


def rec(kind, mode="think", qid="q1", s=0):
    return make_record(qid, s, mode, kind, CFG, random.Random(0))


def test_outcomes_for_each_kind():
    for kind, outcome in [("correct", "correct"), ("wrong", "wrong"), ("no_answer", "no_answer"),
                          ("truncated", "truncated"), ("error", "error")]:
        for mode in ("think", "default", "reinit"):
            r = score.score_record(rec(kind, mode), CFG)
            assert r["outcome"] == outcome, (kind, mode, r["outcome"])
            assert r["correct"] == (outcome == "correct")


def test_truncated_think_with_draft_answer_is_not_correct():
    r = score.score_record(rec("truncated", "think"), CFG)
    assert r["extraction_rule"] == "unclosed_think" and r["correct"] is False


def test_truncated_reinit_with_draft_answer_is_not_correct():
    r = score.score_record(rec("truncated", "reinit"), CFG)
    assert r["extraction_rule"] == "unclosed_analysis" and r["correct"] is False


def test_visible_tokens_exclude_analysis_block():
    d = score.summarize_mode([score.score_record(rec("correct", "reinit"), CFG)], 0.95)
    assert d["tokens_analysis"]["mean"] > 0
    assert d["tokens_visible"]["mean"] == d["tokens_output"]["mean"] - d["tokens_analysis"]["mean"]


def test_truncated_with_answer_line_still_wrong_but_letter_kept():
    r = rec("correct", "default")
    r["finish_reason"] = "length"
    out = score.score_record(r, CFG)
    assert out["outcome"] == "truncated" and out["extracted_answer"] == r["gold"]


def test_input_record_is_not_modified():
    r = rec("correct")
    before = json.dumps(r, sort_keys=True)
    score.score_record(r, CFG)
    assert json.dumps(r, sort_keys=True) == before


def test_wrong_format_counts_as_near_miss():
    s = score.summarize([score.score_record(rec("no_answer", m), CFG) for m in ("think", "default")], [], CFG, "mem")
    assert all(d["n_near_miss_only"] == 1 for d in s["per_mode"].values())


def test_rule_name_in_config_matches_code():
    from src import extract
    assert CFG["scoring"]["extraction_rule"] == extract.RULE_NAME


def test_wilson_known_value():
    lo, hi = score.wilson_ci(50, 100, 0.95)  # textbook: [0.404, 0.596]
    assert abs(lo - 0.4038) < 1e-3 and abs(hi - 0.5962) < 1e-3
    assert abs(score.wilson_ci(0, 10, 0.95)[0]) < 1e-12  # 0 up to float rounding


def test_mcnemar_exact():
    assert score.mcnemar_exact(0, 0) == 1.0
    assert abs(score.mcnemar_exact(0, 5) - 0.0625) < 1e-12  # 2 * (1/32)
    assert score.mcnemar_exact(3, 3) == 1.0


def test_describe():
    d = score.describe([1, 2, 3, 4, None])
    assert d["n"] == 4 and d["mean"] == 2.5 and d["median"] == 2.5 and d["total"] == 10


def test_summary_counts_every_record():
    recs = make_run(12, 2, CFG)
    scored = [score.score_record(r, CFG) for r in recs]
    s = score.summarize(scored, [], CFG, "mem")
    for m, d in s["per_mode"].items():
        assert d["n_records"] == 24 and sum(d["outcomes"].values()) == 24
        assert d["ci_method"] == "clustered_by_question"
        assert d["n_correct"] == d["outcomes"].get("correct", 0)
    # one paired comparison per pair of modes: think-default, think-reinit, default-reinit
    assert [p["modes"] for p in s["paired"]] == [["think", "default"], ["think", "reinit"], ["default", "reinit"]]
    assert all(p["n_pairs"] == 24 for p in s["paired"]) and s["missing_schema_fields"] == {}


def test_end_to_end_cli_and_overwrite_guard():
    with tempfile.TemporaryDirectory() as d:
        g = Path(d) / "generations.jsonl"
        lines = [json.dumps(r) for r in make_run(4, 1, CFG)] + ["{not json"]
        g.write_text("\n".join(lines) + "\n")
        score.main([str(g)])
        s = json.loads((Path(d) / "summary.json").read_text())
        assert s["corrupt_lines"][0]["line"] == 13 and s["n_records"] == 12
        assert s["per_mode"]["think"]["ci_method"] == "wilson"
        assert len((Path(d) / "scored.jsonl").read_text().splitlines()) == 12
        try:
            score.main([str(g)])
        except SystemExit:
            return
    raise AssertionError("expected refusal to overwrite")


def test_lenient_beside_official_and_truncation_still_wrong():
    r = rec("correct", "reinit")
    gold = r["gold"]
    r["output_text"] = f"analysis...\nAnswer: {gold}\n</think>\n\nanswer: {gold}"   # no </analysis>
    out = score.score_record(r, CFG)
    assert out["correct"] is False and out["lenient_correct"] is True and out["lenient_answer"] == gold
    r["finish_reason"] = "length"
    assert score.score_record(r, CFG)["lenient_correct"] is False


def test_summary_has_lenient_accuracy():
    recs = [score.score_record(rec(k, "reinit", qid=f"q{i}"), CFG) for i, k in enumerate(["correct", "wrong", "no_answer"])]
    d = score.summarize_mode(recs, 0.95)
    assert d["n_correct_lenient"] >= d["n_correct"] and "ci_lenient" in d


def test_lenient_rule_name_in_config_matches_code():
    from src import extract
    assert CFG["scoring"]["lenient_rule"] == extract.LENIENT_RULE_NAME


def test_repetition_rate_and_loop_count():
    assert score.repetition_rate(None, 4) is None and score.repetition_rate([1, 2], 4) is None
    assert score.repetition_rate(list(range(10)), 4) == 0.0              # no window repeats
    loop = [1, 2, 3] * 10                                                 # one sentence re-emitted
    assert score.repetition_rate(loop, 3) == (28 - 3) / 28                # all windows after the first 3 repeat
    r = score.score_record(rec("correct", "reinit"), CFG)
    assert r["n_analysis_open_tags"] == 0 and r["n_analysis_close_tags"] == 1
    d = score.summarize_mode([r], 0.95, CFG["scoring"]["loop_threshold"])
    assert d["n_reopened_analysis"] == 0                                 # (fake ids repeat by construction)
    assert d["n_looping"] == int(r["repetition_rate"] >= CFG["scoring"]["loop_threshold"])


def test_strict_v2_counts_a_correct_strict_field_even_when_v3_disagrees():
    r = rec("correct", "default")
    gold = r["gold"]
    other = next(L for L in "ABCD" if L != gold)
    r["output_text"] = f'work\n"answer": "{gold}"\nAnswer: {other}'      # v3 takes the later answer line
    s = score.score_record(r, CFG)
    assert s["outcome"] == "wrong" and s["extraction_detail"]["strict_letter"] == gold
    assert score.summarize_mode([s], 0.95)["n_correct_strict_v2"] == 1
