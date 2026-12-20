"""Prompts of the benchmarks other than GPQA: AIME, IFEval, LiveCodeBench, AA-LCR.

Purpose : the exact prompt text per benchmark and mode, agreed with the user on 2026-12-19. GPQA's
          prompts stay in src/prompts.py. Each benchmark has its own hash, so editing one prompt
          does not invalidate runs or training data of another.
Inputs  : a benchmark name, a mode (think, default, reinit) and the benchmark's fields (FIELDS).
Outputs : build_text -> the complete prompt string, with the same chat markers and assistant
          starts as GPQA (src/prompts.wrap_turns).
Pipeline: src/benchmarks.py (questions) -> [benchmark_prompts] -> src/generate.py --benchmark ->
          src/benchmark_score.py.

Every mode asks for reasoning under 1,000 tokens (user, 2026-12-19). IFEval's think/default prompt asks
for silent reasoning: in default mode everything the model writes is checked, so visible reasoning
would break constraints such as word counts or "no commas".

think and default share one user prompt and send no system turn; reinit has both. All examples are
synthetic (no benchmark items). Where the final answer goes:
  aime           \\boxed{integer}
  ifeval         the response itself, with nothing around it (reinit: everything after </analysis>)
  livecodebench  one ```python code block
  aa_lcr         a last line "Final answer: ..."
"""
from __future__ import annotations

import hashlib
import re

from src import prompts

# What each benchmark's question supplies:
#   format_block   : LiveCodeBench's own format text (stdin/stdout instruction or starter code)
#   documents_text : AA-LCR's documents, joined with its official BEGIN/END DOCUMENT lines
FIELDS = {
    "aime": ("question",),
    "ifeval": ("question",),
    "livecodebench": ("question", "format_block"),
    "aa_lcr": ("documents_text", "question"),
}

# ---------------------------------------------------------------------- aime
AIME_PROMPT = r"""Solve the following competition mathematics problem. The answer is an integer from 0 to 999.

Try to keep your entire reasoning under 1,000 tokens.

The examples below show the final-answer format.

Example 1
Problem: How many positive integers less than 100 are divisible by 3 or 5?
Example response:
Reasoning: There are 33 multiples of 3, 19 of 5, and 6 of 15, so 33 + 19 - 6 = 46.
\boxed{46}

Example 2
Problem: A right triangle has legs 9 and 12. The altitude to the hypotenuse has length m/n, where m and n are relatively prime positive integers. Find m + n.
Example response:
Reasoning: The hypotenuse is 15, so the altitude is 9*12/15 = 36/5, and m + n = 41.
\boxed{41}

Example 3
Problem: Find the remainder when 7^2026 is divided by 100.
Example response:
Reasoning: 7^4 = 2401 leaves remainder 1, and 2026 leaves remainder 2 when divided by 4, so the result is 7^2 = 49.
\boxed{49}

Now solve the following problem.

Problem: {question}

Please reason step by step, and put your final answer within \boxed{}."""

AIME_REINIT_SYSTEM = r"""You are an expert competition mathematician in algebra, combinatorics, geometry, number theory, and probability. You solve AIME problems with exact, carefully checked reasoning."""

AIME_REINIT_PROMPT = r"""Your task is to solve a challenging competition mathematics problem. The answer is an integer from 0 to 999.

Continue writing inside the <analysis> block that has already been opened for you. Do not write another opening <analysis> tag.
Complete these three steps in order inside that block:
1. Deconstruct: define the variables, list every constraint, state exactly what must be reported, and choose a method.
2. Derivation: carry out the solution with exact arithmetic. Justify case splits and counting arguments. If a method stalls, say so in one line and switch.
3. Verification: check the result independently by substitution, a small case, or a second count. Confirm that you are reporting the requested quantity, such as m + n rather than m/n.

Try to keep the entire analysis under 1,000 tokens. Write each step once, skip routine algebra, and redo a step only if verification finds a specific error.

After step 3, generate the closing tag </analysis> exactly once, on its own line. Put the final answer only after </analysis>.

The examples show the required analysis structure and final-answer format.

Example 1 (counting)
Problem: How many positive integers less than 100 are divisible by 3 or 5?
<analysis>
1. Deconstruct: Count n from 1 to 99 with 3 | n or 5 | n. Use inclusion-exclusion.
2. Derivation: There are 33 multiples of 3, 19 of 5, and 6 of 15, so 33 + 19 - 6 = 46.
3. Verification: Integers divisible by neither: 99 - 46 = 53. Each block of 15 has 8, so 1-90 has 48, and 91, 92, 94, 97, 98 add 5. Total 53, as required.
</analysis>
\boxed{46}

Example 2 (geometry)
Problem: A right triangle has legs 9 and 12. The altitude to the hypotenuse has length m/n, where m and n are relatively prime positive integers. Find m + n.
<analysis>
1. Deconstruct: Find the altitude in lowest terms, then report m + n. Compute the area in two ways.
2. Derivation: The hypotenuse is 15. Then 9*12/2 = 15h/2, so h = 108/15 = 36/5 and m + n = 41.
3. Verification: gcd(36, 5) = 1, and h = 7.2 is shorter than both legs. The sum is requested, not the length.
</analysis>
\boxed{41}

Example 3 (number theory)
Problem: Find the remainder when 7^2026 is divided by 100.
<analysis>
1. Deconstruct: Find 7^2026 mod 100 using the cycle of powers of 7.
2. Derivation: 7^4 = 2401 = 1 mod 100, and 2026 = 4*506 + 2, so 7^2026 = 7^2 = 49 mod 100.
3. Verification: Modulo 4, (-1)^2026 = 1 and 49 = 1. Modulo 25, 7^2 = -1 and (-1)^1013 = -1 = 49. Both agree.
</analysis>
\boxed{49}

Now solve the following problem.

Problem: {question}

Please put your final answer within \boxed{} after </analysis>."""

# ---------------------------------------------------------------------- ifeval
IFEVAL_PROMPT = r"""Respond to the following request and follow every instruction in it exactly.

Reason step by step about every instruction silently, and try to keep your entire reasoning under 1,000 tokens. Output only the response itself. Do not add an introduction, an explanation, or a note about the instructions unless the request asks for one.

Use these examples as a guide to the expected final-answer format.

Example 1
Request: Write a two-sentence description of a lighthouse. Do not use any commas.
Example response:
A lighthouse stands on the coast and shines a bright beam across the water. Its light guides ships safely past rocks at night.

Example 2
Request: List the benefits of daily walking in exactly 3 markdown bullet points. End with the exact phrase "Keep moving."
Example response:
* It strengthens the heart.
* It improves mood.
* It helps you sleep better.

Keep moving.

Example 3
Request: Give the city and country of the Eiffel Tower. Your entire output must be a JSON object with the keys "city" and "country".
Example response:
{"city": "Paris", "country": "France"}

Now respond to the following request.

Request: {question}"""

IFEVAL_REINIT_SYSTEM = r"""You are an expert writer and editor who follows instructions exactly. You treat every constraint on length, format, wording, case, punctuation, and language as mandatory."""

IFEVAL_REINIT_PROMPT = r"""Your task is to respond to a request that contains one or more strict constraints.

Continue writing inside the <analysis> block that has already been opened for you. Do not write another opening <analysis> tag.
Complete these three steps in order inside that block:
1. Deconstruct: state the task and list every constraint, including counts, required or forbidden words, case, punctuation, language, sections, and exact opening or closing text.
2. Derivation: plan a response that meets all constraints together. Draft only the parts where a constraint is easy to break. For a minimum length, plan to exceed it clearly; for a maximum, stay clearly below it.
3. Verification: check the plan against each constraint and fix any conflict.

Try to keep the entire analysis under 1,000 tokens, and do not write the full response twice. This limit does not apply to the response itself.

After step 3, generate the closing tag </analysis> exactly once, on its own line. After </analysis>, write only the response itself: no label, introduction, or comment on the constraints. The constraints apply to that text.

The examples show the required analysis structure and final-answer format.

Example 1
Request: Write a two-sentence description of a lighthouse. Do not use any commas.
<analysis>
1. Deconstruct: Describe a lighthouse. Constraints: exactly 2 sentences; no commas.
2. Derivation: Sentence 1 covers its place and beam. Sentence 2 covers its purpose. Avoid lists, which need commas.
3. Verification: Two periods, no commas.
</analysis>
A lighthouse stands on the coast and shines a bright beam across the water. Its light guides ships safely past rocks at night.

Example 2
Request: List the benefits of daily walking in exactly 3 markdown bullet points. End with the exact phrase "Keep moving."
<analysis>
1. Deconstruct: Benefits of walking. Constraints: exactly 3 bullets; the last text is "Keep moving."
2. Derivation: Bullets on heart, mood, and sleep. Put the phrase on its own line so it is not a fourth bullet.
3. Verification: Three lines start with "* ", and nothing follows the closing phrase.
</analysis>
* It strengthens the heart.
* It improves mood.
* It helps you sleep better.

Keep moving.

Example 3
Request: Give the city and country of the Eiffel Tower. Your entire output must be a JSON object with the keys "city" and "country".
<analysis>
1. Deconstruct: Give a location. Constraints: the entire output is JSON, with exactly the two named keys.
2. Derivation: The values are Paris and France. Use no text or code fence around the object.
3. Verification: Double quotes, both keys present, valid JSON.
</analysis>
{"city": "Paris", "country": "France"}

Now respond to the following request.

Request: {question}"""

# ---------------------------------------------------------------------- livecodebench
LIVECODEBENCH_PROMPT = r"""Write a correct and efficient Python program for the following programming problem.

Reason step by step about the algorithm, its complexity, and edge cases, and try to keep your entire reasoning under 1,000 tokens. This limit does not apply to the final code. Put the complete solution in exactly one ```python code block at the end.

The examples below show the final-answer format.

Example 1
Question: Given N (N <= 200000) and then N integers, print the number of distinct values.
Format: Read from stdin and write to stdout.
Example response:
Reasoning: A set keeps one copy of each value, in O(N) time.
```python
import sys

def main():
    data = sys.stdin.read().split()
    n = int(data[0])
    print(len(set(data[1:n + 1])))

main()
```

Example 2
Question: Return the length of the longest run of equal consecutive characters in s.
Format: Use the starter code: class Solution: def longestRun(self, s: str) -> int:
Example response:
Reasoning: Scan once, resetting the run when the character changes, in O(n) time.
```python
class Solution:
    def longestRun(self, s: str) -> int:
        best = run = 0
        prev = ""
        for c in s:
            run = run + 1 if c == prev else 1
            prev = c
            best = max(best, run)
        return best
```

Example 3
Question: Given N, K (N <= 200000) and then N integers, print the number of pairs i < j with A_i + A_j = K.
Format: Read from stdin and write to stdout.
Example response:
Reasoning: For each x, add the number of earlier values equal to K - x, using a dictionary, in O(N) time.
```python
import sys

def main():
    data = list(map(int, sys.stdin.read().split()))
    n, k = data[0], data[1]
    seen = {}
    total = 0
    for x in data[2:n + 2]:
        total += seen.get(k - x, 0)
        seen[x] = seen.get(x, 0) + 1
    print(total)

main()
```

Now solve the following problem.

### Question:
{question}

### Format:
{format_block}

### Answer: (use the provided format with backticks)"""

LIVECODEBENCH_REINIT_SYSTEM = r"""You are an expert competitive programmer in Python. You write correct programs that meet the time limit and handle every edge case."""

LIVECODEBENCH_REINIT_PROMPT = r"""Your task is to solve a competitive programming problem in Python. The program is tested on hidden inputs, including the largest sizes allowed.

Continue writing inside the <analysis> block that has already been opened for you. Do not write another opening <analysis> tag.
Complete these three steps in order inside that block:
1. Deconstruct: state the required output, the input format, the limits, and the time complexity they allow.
2. Derivation: choose an algorithm, explain why it is correct, and describe its state and main loop in words.
3. Verification: trace a sample input, then check the smallest input, the largest input, ties or duplicates, and whether Python is fast enough.

Try to keep the entire analysis under 1,000 tokens. Do not write the full program inside it, and redo a step only if verification finds a specific error. This limit does not apply to the final code.

After step 3, generate the closing tag </analysis> exactly once, on its own line. After </analysis>, give the complete solution in exactly one ```python code block. Use the starter code's names and signature if it is given; otherwise read stdin and print only the required output.

The examples show the required analysis structure and final-answer format.

Example 1
Question: Given N (N <= 200000) and then N integers, print the number of distinct values.
Format: Read from stdin and write to stdout.
<analysis>
1. Deconstruct: Output one count. N = 200000 allows O(N log N) or better.
2. Derivation: A set holds each value once, so its size is the answer. O(N).
3. Verification: 3 1 3 2 1 gives {1, 2, 3}, so 3. N = 1 gives 1.
</analysis>
```python
import sys

def main():
    data = sys.stdin.read().split()
    n = int(data[0])
    print(len(set(data[1:n + 1])))

main()
```

Example 2
Question: Return the length of the longest run of equal consecutive characters in s.
Format: Use the starter code: class Solution: def longestRun(self, s: str) -> int:
<analysis>
1. Deconstruct: Return one integer using the given method. One pass is enough.
2. Derivation: Keep the current run and the best run. Extend on an equal character; otherwise reset to 1. O(n).
3. Verification: "aabbbc" gives 3, "a" gives 1, and "" gives 0.
</analysis>
```python
class Solution:
    def longestRun(self, s: str) -> int:
        best = run = 0
        prev = ""
        for c in s:
            run = run + 1 if c == prev else 1
            prev = c
            best = max(best, run)
        return best
```

Example 3
Question: Given N, K (N <= 200000) and then N integers, print the number of pairs i < j with A_i + A_j = K.
Format: Read from stdin and write to stdout.
<analysis>
1. Deconstruct: Count pairs. Checking all pairs is O(N^2), too slow for N = 200000.
2. Derivation: Scan left to right with a dictionary of earlier counts. For x, add the count of K - x, then record x. O(N).
3. Verification: K = 6 with 3 3 3 1 gives 0 + 1 + 2 + 0 = 3. Counting before recording x stops self-pairing.
</analysis>
```python
import sys

def main():
    data = list(map(int, sys.stdin.read().split()))
    n, k = data[0], data[1]
    seen = {}
    total = 0
    for x in data[2:n + 2]:
        total += seen.get(k - x, 0)
        seen[x] = seen.get(x, 0) + 1
    print(total)

main()
```

Now solve the following problem.

### Question:
{question}

### Format:
{format_block}

### Answer: (close </analysis> first, then use the provided format with backticks)"""

# ---------------------------------------------------------------------- aa_lcr
AA_LCR_PROMPT = r"""Answer a question that requires combining information from several documents.

The examples below show the final-answer format.

Example 1
Documents: [Report 2023] Northwind revenue was $120 million. [Report 2024] Northwind revenue was $150 million.
Question: By what percentage did Northwind's revenue grow from 2023 to 2024?
Example response:
Reasoning: Revenue rose from $120 million to $150 million, and 30/120 = 25%.
Final answer: 25%

Example 2
Documents: [Policy] Grants above $50,000 need board approval. [Register] Alder: $48,000, approved by the director. Birch: $62,000, approved by the board. Cedar: $75,000, approved by the director.
Question: Which grant broke the approval policy?
Example response:
Reasoning: Birch and Cedar exceed $50,000, and only Cedar lacked board approval.
Final answer: Cedar

Example 3
Documents: [First half] Operating costs: Q1 $40 million, Q2 $44 million. [Second half] Operating costs: Q3 $55 million, Q4 $55 million.
Question: Which quarter had the largest percentage increase in operating costs over the previous quarter, and what was it?
Example response:
Reasoning: The increases were Q2 10%, Q3 25%, and Q4 0%.
Final answer: Q3, 25%

The real documents follow.

BEGIN INPUT DOCUMENTS

{documents_text}

END INPUT DOCUMENTS

Answer the following question using the input documents provided above.

START QUESTION

{question}

END QUESTION

Reason step by step through the relevant facts and any calculation, and try to keep your entire reasoning under 1,000 tokens. Then give one definitive answer on the last line as "Final answer: ...". Include every item, unit, and format the question asks for."""

AA_LCR_REINIT_SYSTEM = r"""You are an expert analyst of long business, legal, government, and academic documents. You combine evidence across documents precisely and rely only on what they state."""

AA_LCR_REINIT_PROMPT = r"""Your task is to answer a question that requires finding and combining information from several long documents.

The examples show the required analysis structure and final-answer format.

Example 1
Documents: [Report 2023] Northwind revenue was $120 million. [Report 2024] Northwind revenue was $150 million.
Question: By what percentage did Northwind's revenue grow from 2023 to 2024?
<analysis>
1. Deconstruct: Need 2023 and 2024 revenue for the same company, reported as a percentage.
2. Derivation: Report 2023: $120 million. Report 2024: $150 million. (150 - 120)/120 = 25%.
3. Verification: Same company, measure, and unit. The base year is 2023: 120 x 1.25 = 150.
</analysis>
Final answer: 25%

Example 2
Documents: [Policy] Grants above $50,000 need board approval. [Register] Alder: $48,000, approved by the director. Birch: $62,000, approved by the board. Cedar: $75,000, approved by the director.
Question: Which grant broke the approval policy?
<analysis>
1. Deconstruct: Need the approval rule and each grant's amount and approver.
2. Derivation: Policy: above $50,000 needs the board. Register: Birch and Cedar are above it; Birch had board approval and Cedar did not.
3. Verification: Alder is below the threshold. Every grant was checked, and only Cedar fails.
</analysis>
Final answer: Cedar

Example 3
Documents: [First half] Operating costs: Q1 $40 million, Q2 $44 million. [Second half] Operating costs: Q3 $55 million, Q4 $55 million.
Question: Which quarter had the largest percentage increase in operating costs over the previous quarter, and what was it?
<analysis>
1. Deconstruct: Need costs for all four quarters, then each percentage change. Report the quarter and the value.
2. Derivation: Q2: 4/40 = 10%. Q3: 11/44 = 25%. Q4: 0/55 = 0%. The largest is Q3.
3. Verification: The Q3 change spans both documents and uses Q2 as its base. Both requested items are ready.
</analysis>
Final answer: Q3, 25%

The real documents follow.

BEGIN INPUT DOCUMENTS

{documents_text}

END INPUT DOCUMENTS

Answer the following question using the input documents provided above.

START QUESTION

{question}

END QUESTION

Continue writing inside the <analysis> block that has already been opened for you. Do not write another opening <analysis> tag.
Complete these three steps in order inside that block:
1. Deconstruct: list the facts needed, the conditions on them (entity, period, unit, definition), and the output format requested.
2. Derivation: record each fact with the document it comes from, then combine or calculate. For "which" or "how many" questions, check every candidate.
3. Verification: confirm that entity, period, and unit match the question, recheck the arithmetic, and look for exceptions or later corrections in the documents.

Try to keep the entire analysis under 1,000 tokens. Record only relevant facts, do not summarize whole documents, and do not use outside knowledge to fill a gap.

After step 3, generate the closing tag </analysis> exactly once, on its own line. Then give one definitive answer on a single line as "Final answer: ...", with every item, unit, and format the question asks for."""

# benchmark -> (think/default user prompt, reinit system prompt, reinit user prompt)
PROMPTS = {
    "aime": (AIME_PROMPT, AIME_REINIT_SYSTEM, AIME_REINIT_PROMPT),
    "ifeval": (IFEVAL_PROMPT, IFEVAL_REINIT_SYSTEM, IFEVAL_REINIT_PROMPT),
    "livecodebench": (LIVECODEBENCH_PROMPT, LIVECODEBENCH_REINIT_SYSTEM, LIVECODEBENCH_REINIT_PROMPT),
    "aa_lcr": (AA_LCR_PROMPT, AA_LCR_REINIT_SYSTEM, AA_LCR_REINIT_PROMPT),
}

PROMPT_HASHES = {
    b: hashlib.sha256("\x00".join(
        texts + tuple(prompts.ASSISTANT_PREFIX[m] for m in prompts.MODES)).encode()).hexdigest()[:16]
    for b, texts in PROMPTS.items()
}


def build_messages(benchmark: str, mode: str, **fields: str) -> list[dict]:
    """The chat messages of one question (for the parity check against the official template)."""
    if benchmark not in PROMPTS:
        raise ValueError(f"unknown benchmark {benchmark!r}; expected one of {tuple(PROMPTS)}")
    if mode not in prompts.MODES:
        raise ValueError(f"unknown mode {mode!r}; expected one of {prompts.MODES}")
    if set(fields) != set(FIELDS[benchmark]):
        raise ValueError(f"{benchmark} needs exactly the fields {FIELDS[benchmark]}, got {tuple(fields)}")
    shared, system, reinit = PROMPTS[benchmark]
    # One pass over the template only: braces in the template's code/LaTeX and in the question
    # (even a literal "{question}") stay as they are, which str.format would not allow.
    user = re.sub(r"\{(" + "|".join(fields) + r")\}", lambda m: fields[m[1]],
                  reinit if mode == "reinit" else shared)
    msgs = [{"role": "system", "content": system}] if mode == "reinit" else []
    # The official template trims message content; do the same (questions may end in blank lines).
    return msgs + [{"role": "user", "content": user.strip()}]


def build_text(benchmark: str, mode: str, **fields: str) -> str:
    """The complete raw input string: [system turn] + user turn + start of assistant turn."""
    msgs = build_messages(benchmark, mode, **fields)
    system = msgs[0]["content"] if mode == "reinit" else None
    return prompts.wrap_turns(mode, system, msgs[-1]["content"])
