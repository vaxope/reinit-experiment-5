"""Unit tests for src/benchmark_prompts.py. Run: python3 tests/run_all.py"""
import json
import re

from src import benchmark_prompts as bp
from src import prompts

# question text with braces and a literal placeholder: both must come through unchanged
VALUES = {"question": "Find \\frac{1}{2} of {question} {documents_text}.", "format_block": "Use {braces}.",
          "documents_text": "BEGIN DOCUMENT 1:\nalpha\nEND DOCUMENT 1"}


def _fields(b):
    return {k: VALUES[k] for k in bp.FIELDS[b]}


def test_every_prompt_is_filled_once_and_starts_like_gpqa():
    for b in bp.PROMPTS:
        for mode in prompts.MODES:
            t = bp.build_text(b, mode, **_fields(b))
            assert t.endswith("<|im_start|>assistant\n" + prompts.ASSISTANT_PREFIX[mode]), (b, mode)
            assert ("<|im_start|>system\n" in t) == (mode == "reinit"), (b, mode)
            for v in _fields(b).values():
                assert t.count(v) == 1, (b, mode, v)
        think, default = (bp.build_messages(b, m, **_fields(b)) for m in ("think", "default"))
        assert think == default, b


def test_every_prompt_asks_for_reasoning_under_1000_tokens():
    for b, (shared, _, reinit) in bp.PROMPTS.items():
        assert reinit.count("Try to keep the entire analysis under 1,000 tokens") == 1, b
        assert len(re.findall("[Tt]ry to keep your entire reasoning under 1,000 tokens", shared)) == 1, b
        assert "eason step by step" in shared and "as much reasoning" not in shared, b


def test_reinit_examples_close_the_block_and_answer_as_think_and_default():
    """The three examples give the same final answers in both prompts, after a closed block."""
    for b, (shared, _, reinit) in bp.PROMPTS.items():
        blocks = re.findall(r"^<analysis>\n1\. Deconstruct: .*\n2\. Derivation: .*\n3\. Verification: .*\n</analysis>\n(.+)",
                            reinit, re.M)
        assert len(blocks) == 3, b
        for first_line in blocks:
            assert first_line in shared, (b, first_line)


def test_code_and_json_examples_are_valid():
    for text in (bp.LIVECODEBENCH_PROMPT, bp.LIVECODEBENCH_REINIT_PROMPT):
        code = re.findall(r"^```python\n(.*?)^```", text, re.M | re.S)
        assert len(code) == 3
        for c in code:
            compile(c, "example", "exec")
    assert json.loads(re.search(r"^\{.*\}$", bp.IFEVAL_REINIT_PROMPT, re.M)[0]) == {"city": "Paris", "country": "France"}


def test_wrong_benchmark_mode_or_fields_are_refused():
    for args, kw in ((("gpqa", "think"), {"question": "q"}), (("aime", "nothink"), {"question": "q"}),
                     (("aime", "think"), {}), (("ifeval", "think"), {"question": "q", "options": "x"})):
        try:
            bp.build_text(*args, **kw)
        except ValueError:
            continue
        raise AssertionError((args, kw))


def test_template_parity_with_real_tokenizer():
    """As tests/test_prompts.py: our text equals the official template's (reinit: + "<analysis>\\n")."""
    try:
        from transformers import AutoTokenizer
    except ImportError:
        return "SKIP: transformers not installed"
    from src.config import load_config
    m = load_config()["model"]
    tok = AutoTokenizer.from_pretrained(m["name"], revision=m["revision"])
    for b in bp.PROMPTS:
        for mode in prompts.MODES:
            official = tok.apply_chat_template(bp.build_messages(b, mode, **_fields(b)), tokenize=False,
                                               add_generation_prompt=True, enable_thinking=prompts.enable_thinking(mode))
            assert official + prompts.official_suffix(mode) == bp.build_text(b, mode, **_fields(b)), (b, mode)
