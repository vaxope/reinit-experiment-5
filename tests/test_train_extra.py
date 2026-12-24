"""Unit tests for src/train_extra.py (DAPO-Math-17K and RLVR-IFeval -> training question files).

Synthetic rows only (no dataset text). The real build is python -m src.train_extra.
"""
from src.train_extra import dapo_rows, decontaminate, load_config, rlvr_rows

CFG = load_config()


def dapo(p, gold, idx):
    c = CFG["dapo_math"]
    return {"prompt": [{"role": "user", "content": c["strip_prefix"] + p + c["strip_suffix"]}],
            "reward_model": {"ground_truth": gold}, "extra_info": {"index": idx}}


def test_dapo_dedups_strips_the_wrapper_and_keeps_only_aime_range_answers():
    rows = [dapo("P1", "34", "a")] * 100 + [dapo("P2", "1000", "b"), dapo("P3", "-2", "c"),
                                            dapo("P4", "5", "d"), dapo("P4", "6", "e"), dapo("P5", "007", "f")]
    items, stats = dapo_rows(iter(rows), CFG["dapo_math"])
    assert [(i["fields"]["question"], i["gold"]) for i in items] == [("P1", "34"), ("P5", "7")]
    assert items[0]["qid"] == "dapo_a" and items[0]["prompt"] == items[0]["benchmark"] == "aime"
    assert stats == {"rows": 105, "distinct": 5, "answer_not_0_999": 2, "conflicting_answers": 1}
    try:
        dapo_rows([{"prompt": [{"role": "user", "content": "no wrapper"}], "reward_model": {"ground_truth": "1"},
                    "extra_info": {"index": "z"}}], CFG["dapo_math"])
    except ValueError:
        return
    raise AssertionError("a row without DAPO's wrapper must stop the build")


def test_rlvr_keeps_the_set_arguments_of_its_check():
    gt = '{"func_name": "verify_paragraph_count", "N": 3, "word": null}'
    rows = [{"messages": [{"role": "user", "content": " Write.\n"}], "ground_truth": gt, "constraint_type": "t"},
            {"messages": [{"role": "user", "content": "Write."}], "ground_truth": gt, "constraint_type": "t"},
            {"messages": [{"role": "system", "content": "s"}, {"role": "user", "content": "x"}], "ground_truth": gt}]
    items, stats = rlvr_rows(iter(rows), CFG["rlvr_ifeval"])
    assert len(items) == 1 and items[0]["check"] == {"func_name": "verify_paragraph_count", "N": 3}
    assert items[0]["benchmark"] == "rlvr_ifeval" and items[0]["prompt"] == "ifeval" and items[0]["gold"] is None
    assert stats == {"rows": 3, "duplicate": 1, "not_one_user_message": 1}


def test_overlap_with_a_test_question_is_dropped_but_shared_boilerplate_is_not():
    words = " ".join(f"w{i}" for i in range(13))
    boiler = " ".join(f"b{i}" for i in range(13))
    test = [{"fields": {"question": f"{words} and {boiler}"}}]
    items = [{"qid": f"q{i}", "fields": {"question": f"task {i} {boiler}"}} for i in range(3)] + \
            [{"qid": "copy", "fields": {"question": f"x {words} y"}}]
    keep, dropped = decontaminate(items, test, 13)
    assert [d["qid"] for d in dropped] == ["q0", "q1", "q2", "copy"]
    keep, dropped = decontaminate(items, test, 13, boilerplate_min=3)   # boiler is in 3 training items
    assert [d["qid"] for d in dropped] == ["copy"] and len(keep) == 3
