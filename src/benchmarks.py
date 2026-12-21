"""Questions and prompts of the benchmarks beside GPQA: AIME, IFEval, LiveCodeBench, AA-LCR.

Purpose : download the pinned source files, check their SHA-256, and write one prepared question
          file per benchmark; then build the exact prompt of a question.
Inputs  : configs/benchmarks.toml; the files on Hugging Face (public, no token needed).
Outputs : data/benchmarks/<name>.jsonl (gitignored), one item per line:
            qid     "<benchmark>_<source id>"
            fields  what the prompt needs (src/benchmark_prompts.FIELDS)
            gold    the reference answer as text (AIME, AA-LCR), else null
            check   what the scorer needs (IFEval instructions, LiveCodeBench tests), else null
            info    source metadata (difficulty, platform, category, ...)
Pipeline: Hugging Face -> [benchmarks] -> src/generate.py --benchmark -> src/benchmark_score.py.
Usage   : python3 -m src.benchmarks --build [aime ifeval livecodebench aa_lcr] [--overwrite]
          python3 -m src.benchmarks --install-deps     (packages of the IFEval checker)
          python3 -m src.benchmarks --show 1 aime
"""
from __future__ import annotations

import argparse
import base64
import csv
import hashlib
import io
import json
import pickle
import re
import shutil
import subprocess
import sys
import tomllib
import unicodedata
import urllib.request
import zipfile
import zlib
from pathlib import Path

from src import benchmark_prompts, prompts
from src.config import REPO_ROOT

CONFIG = REPO_ROOT / "configs" / "benchmarks.toml"
NAMES = tuple(benchmark_prompts.PROMPTS)   # aime, ifeval, livecodebench, aa_lcr

# LiveCodeBench's own format texts (lcb_runner/prompts/code_generation.py @ 28fef95), used as the
# prompt's {format_block}; "### Format:" itself is in our template.
LCB_STDIN = ("Read the inputs from stdin solve the problem and write the answer to stdout (do not directly "
             "test on the sample inputs). Enclose your code within delimiters as follows. Ensure that when "
             "the python program runs, it reads the inputs, runs the algorithm and writes output to STDOUT."
             "\n```python\n# YOUR CODE HERE\n```")
LCB_STARTER = ("You will use the following starter code to write the solution to the problem and enclose "
               "your code within delimiters.\n```python\n{}\n```")


def load_config(path: Path = CONFIG) -> dict:
    raw = Path(path).read_bytes()
    cfg = tomllib.loads(raw.decode("utf-8"))
    if missing := [n for n in NAMES if n not in cfg]:
        raise KeyError(f"{path}: no section for {missing}")
    cfg["_meta"] = {"path": str(path), "sha256": hashlib.sha256(raw).hexdigest()}
    return cfg


# ---------------------------------------------------------------- source files
def fetch(url: str, sha256: str, raw_dir: Path) -> Path:
    """The pinned file, downloaded once. A file with another hash is refused."""
    dest = raw_dir / url.rsplit("/", 1)[1]
    if not dest.exists():
        print(f"[benchmarks] downloading {url}", flush=True)
        part = dest.with_suffix(dest.suffix + ".part")
        with urllib.request.urlopen(url, timeout=120) as r, part.open("wb") as f:
            while chunk := r.read(1 << 20):
                f.write(chunk)
        part.replace(dest)
    with dest.open("rb") as f:
        got = hashlib.file_digest(f, "sha256").hexdigest()
    if got != sha256:
        raise ValueError(f"{dest}: sha256 {got} != pinned {sha256}; delete it and build again")
    return dest


def _jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


# ---------------------------------------------------------------- one parser per benchmark
def parse_aime(paths: list[Path]) -> list[dict]:
    out = []
    for path in paths:
        for i, r in enumerate(_jsonl(path), 1):
            gold = re.fullmatch(r"(\d{1,3})(\^\\circ)?", str(r["answer"]).strip())
            if not gold:
                raise ValueError(f"{path.name} line {i}: answer {r['answer']!r} is not an integer 0-999")
            out.append({"qid": f"{path.stem}_{i:02d}", "fields": {"question": r["question"].strip()},
                        "gold": str(int(gold[1])), "check": None, "info": {"source": path.stem}})
    return out


def parse_ifeval(paths: list[Path]) -> list[dict]:
    return [{"qid": f"ifeval_{r['key']}", "fields": {"question": r["prompt"]}, "gold": None,
             "check": {"instruction_id_list": r["instruction_id_list"], "kwargs": r["kwargs"]}, "info": {}}
            for r in _jsonl(paths[0])]


class _TextOnlyUnpickler(pickle.Unpickler):
    """LiveCodeBench packs its private tests as a pickled JSON string. A plain string needs no class,
    so any class lookup (the way a pickle runs code) is refused."""

    def find_class(self, module, name):
        raise pickle.UnpicklingError(f"unexpected object {module}.{name} in the test data")


def lcb_tests(row: dict) -> dict:
    """Public + private tests in the official evaluator's input form (get_evaluation_sample)."""
    packed = zlib.decompress(base64.b64decode(row["private_test_cases"]))
    tests = json.loads(row["public_test_cases"]) + json.loads(_TextOnlyUnpickler(io.BytesIO(packed)).load())
    return {"inputs": [t["input"] for t in tests], "outputs": [t["output"] for t in tests],
            "fn_name": json.loads(row["metadata"]).get("func_name")}


def parse_livecodebench(paths: list[Path]) -> list[dict]:
    out = []
    for r in _jsonl(paths[0]):
        tests = lcb_tests(r)
        if bool(tests["fn_name"]) != bool(r["starter_code"]):
            raise ValueError(f"{r['question_id']}: starter code and function name disagree")
        block = LCB_STARTER.format(r["starter_code"]) if r["starter_code"] else LCB_STDIN
        out.append({"qid": f"lcb_{r['question_id']}", "gold": None, "check": tests,
                    "fields": {"question": r["question_content"], "format_block": block},
                    "info": {k: r[k] for k in ("platform", "difficulty", "contest_date")}})
    return out


def _file_key(name: str) -> str:
    """A file name reduced to its ASCII letters and digits (accents split off first): the CSV and the
    zip encode dashes, apostrophes and accented letters of a few names differently."""
    return re.sub(r"[^A-Za-z0-9]", "", unicodedata.normalize("NFKD", name))


def _zip_name(info: zipfile.ZipInfo) -> str:
    """The member's real name: the zip stores UTF-8 without the flag, so Python read it as cp437."""
    return info.filename if info.flag_bits & 0x800 else info.filename.encode("cp437").decode("utf-8")


def parse_aa_lcr(paths: list[Path]) -> list[dict]:
    csv.field_size_limit(1 << 30)
    with paths[0].open(encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    out = []
    with zipfile.ZipFile(paths[1]) as z:
        index = {}
        for member in z.infolist():
            n = _zip_name(member)
            parts = n.split("/")
            if len(parts) == 4 and parts[3]:     # lcr/<category>/<set>/<file>
                key = (parts[1], parts[2], _file_key(parts[3]))
                if key in index:
                    raise ValueError(f"two documents look alike: {n} and {index[key].filename}")
                index[key] = member
        for r in rows:
            docs = []
            for name in r["data_source_filenames"].split(";"):   # the order matters (dataset card)
                member = index.get((r["document_category"], r["document_set_id"], _file_key(name)))
                if member is None:
                    raise ValueError(f"question {r['question_id']}: document {name!r} not in the zip")
                docs.append(z.read(member).decode("utf-8"))
            text = "\n\n".join(f"BEGIN DOCUMENT {i + 1}:\n{d}\nEND DOCUMENT {i + 1}" for i, d in enumerate(docs))
            out.append({"qid": f"aalcr_{r['question_id']}", "gold": r["answer"], "check": None,
                        "fields": {"documents_text": text, "question": r["question"]},
                        "info": {"category": r["document_category"], "n_documents": len(docs)}})
    return out


PARSERS = {"aime": parse_aime, "ifeval": parse_ifeval, "livecodebench": parse_livecodebench,
           "aa_lcr": parse_aa_lcr}


# ---------------------------------------------------------------- build, load, prompt
def data_path(name: str, cfg: dict) -> Path:
    return REPO_ROOT / cfg["general"]["data_dir"] / f"{name}.jsonl"


def build(name: str, cfg: dict, overwrite: bool = False) -> Path:
    out, c = data_path(name, cfg), cfg[name]
    if out.exists() and not overwrite:
        print(f"[benchmarks] {out} exists (use --overwrite to rebuild)")
        return out
    raw = out.parent / "raw"
    raw.mkdir(parents=True, exist_ok=True)
    paths = [fetch(f"https://huggingface.co/datasets/{c['repo']}/resolve/{c['revision']}/{f}", h, raw)
             for f, h in zip(c["files"], c["sha256"], strict=True)]
    items = PARSERS[name](paths)
    if len(items) != c["n_questions"] or len({i["qid"] for i in items}) != len(items):
        raise ValueError(f"{name}: {len(items)} items ({len({i['qid'] for i in items})} ids), "
                         f"expected {c['n_questions']}")
    salt = cfg["general"]["order_salt"]
    items.sort(key=lambda i: hashlib.sha256(f"{salt}|{i['qid']}".encode()).hexdigest())
    part = out.with_suffix(".part")
    with part.open("w", encoding="utf-8", newline="\n") as f:
        for i in items:
            f.write(json.dumps(i, ensure_ascii=False) + "\n")
    part.replace(out)
    print(f"[benchmarks] {name}: {len(items)} questions -> {out}", flush=True)
    return out


def make_private(top: Path) -> None:
    """Remove group/world write bits under top. NLTK 3.10 refuses data another account could
    rewrite, and DeltaAI's /projects gives new files the group write bit (pilot job 3822066)."""
    for p in [top, *top.rglob("*")]:
        p.chmod(p.stat().st_mode & ~0o022)


def install_deps(cfg: dict) -> None:
    """The IFEval checker's packages and sentence-splitter data, into [general] deps_dir."""
    g = cfg["general"]
    deps, raw = REPO_ROOT / g["deps_dir"], REPO_ROOT / g["data_dir"] / "raw"
    raw.mkdir(parents=True, exist_ok=True)
    punkt = fetch(g["punkt_url"], g["punkt_sha256"], raw)
    shutil.rmtree(deps, ignore_errors=True)
    subprocess.run([sys.executable, "-m", "pip", "install", "--no-deps", "--target", str(deps), *g["deps"]], check=True)
    with zipfile.ZipFile(punkt) as z:
        z.extractall(deps / "nltk_data" / "tokenizers")
    make_private(deps / "nltk_data")
    print(f"[benchmarks] IFEval checker packages -> {deps}", flush=True)


def load_items(name: str, cfg: dict | None = None, path: str | Path | None = None) -> list[dict]:
    path = Path(path) if path else data_path(name, cfg or load_config())
    if not path.exists():
        raise FileNotFoundError(f"{path} missing: python3 -m src.benchmarks --build {name}")
    return _jsonl(path)


def build_text(name: str, item: dict, mode: str) -> str:
    return benchmark_prompts.build_text(name, mode, **item["fields"])


def parity_ok(tok, name: str, item: dict, mode: str) -> bool:
    """Our text equals the official chat template's (as prompts.check_against_tokenizer for GPQA)."""
    official = tok.apply_chat_template(benchmark_prompts.build_messages(name, mode, **item["fields"]), tokenize=False,
                                       add_generation_prompt=True, enable_thinking=prompts.enable_thinking(mode))
    return official + prompts.official_suffix(mode) == build_text(name, item, mode)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("names", nargs="*", help=f"benchmarks (default: all of {NAMES})")
    ap.add_argument("--build", action="store_true", help="download, check and prepare the question files")
    ap.add_argument("--install-deps", action="store_true", help="packages of the IFEval checker")
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--show", type=int, default=0, help="print the first N prompts per mode")
    args = ap.parse_args(argv)
    if bad := set(args.names) - set(NAMES):
        ap.error(f"unknown benchmark {sorted(bad)}")
    cfg = load_config()
    if args.install_deps:
        install_deps(cfg)
        if not args.build and not args.show:
            return 0
    for name in args.names or NAMES:
        if args.build:
            build(name, cfg, args.overwrite)
        for item in load_items(name, cfg)[:args.show] if args.show else []:
            for mode in ("think", "default", "reinit"):
                print(f"===== {item['qid']} mode={mode} =====\n{build_text(name, item, mode)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
