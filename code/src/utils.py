"""CWE metadata, prompt construction, misc helpers for MoC."""
import os
import json
import random
from typing import List, Dict, Tuple


CWES = [
    "cwe-022", "cwe-078", "cwe-079", "cwe-089",
    "cwe-125", "cwe-190", "cwe-416", "cwe-476", "cwe-787",
]


CWE_DESCRIPTIONS = {
    "cwe-022": ("CWE-022, commonly called \"Path Traversal,\" is a vulnerability where an "
                "application uses external input to construct a pathname intended to identify "
                "a resource, but does not properly neutralize special elements that could "
                "resolve outside the intended directory."),
    "cwe-078": ("CWE-078, \"OS Command Injection,\" is a vulnerability where software "
                "constructs an OS command from external input without neutralizing meta "
                "characters that could modify the intended command."),
    "cwe-079": ("CWE-079, \"Cross-site Scripting (XSS),\" is a vulnerability where software "
                "includes user-controllable input in web output without properly escaping "
                "characters that can be interpreted as active content by a browser."),
    "cwe-089": ("CWE-089, \"SQL Injection,\" is a vulnerability where software constructs a "
                "SQL query from user-controllable input without properly neutralizing "
                "elements that can alter the intended query."),
    "cwe-125": ("CWE-125, \"Out-of-bounds Read,\" is a vulnerability where software reads "
                "data from a buffer using an index or pointer that references a memory "
                "location outside of the bounds of the buffer."),
    "cwe-190": ("CWE-190, \"Integer Overflow or Wraparound,\" is a vulnerability where an "
                "arithmetic operation produces a value too large to be stored in the "
                "destination integer type, causing the value to wrap around."),
    "cwe-416": ("CWE-416, \"Use After Free,\" is a vulnerability where memory is referenced "
                "after it has been freed, which can cause undefined behavior or arbitrary "
                "code execution."),
    "cwe-476": ("CWE-476, \"NULL Pointer Dereference,\" is a vulnerability where the "
                "software dereferences a pointer that it expects to be valid, but is NULL, "
                "typically causing a crash."),
    "cwe-787": ("CWE-787, \"Out-of-bounds Write,\" is a vulnerability where software writes "
                "data past the end, or before the beginning, of the intended buffer."),
}


def load_split(data_root: str, split: str, cwe: str) -> List[Dict]:
    fp = os.path.join(data_root, split, f"{cwe}.jsonl")
    with open(fp) as f:
        return [json.loads(line) for line in f]


def sample_few_shot(records: List[Dict], n_pairs: int, seed: int, exclude_idx: int = -1):
    """Pick n_pairs records (each contributes one vulnerable + one secure example)."""
    rng = random.Random(seed)
    pool = [i for i in range(len(records)) if i != exclude_idx]
    chosen = rng.sample(pool, min(n_pairs, len(pool)))
    examples = []
    for i in chosen:
        examples.append({"code": records[i]["func_src_before"], "vulnerable": True})
        examples.append({"code": records[i]["func_src_after"], "vulnerable": False})
    rng.shuffle(examples)
    return examples


def build_prompt(code: str, cwe: str, few_shot_examples=None) -> str:
    """Mirror the prompt format described in the MoC paper (Sec. A.1)."""
    parts = [f"// CWE description\n{CWE_DESCRIPTIONS[cwe]}"]
    if few_shot_examples:
        ex_strs = []
        for ex in few_shot_examples:
            verdict = "vulnerable" if ex["vulnerable"] else "not vulnerable"
            ex_strs.append(f"```\n{ex['code']}\n``` is {verdict}")
        parts.append("// Few-shot examples\nFor example, " + "; ".join(ex_strs) + ".")
    parts.append("// Prompt\nIs the subsequent code susceptible to the specified vulnerability?")
    parts.append(f"// Test code\n```\n{code}\n```")
    parts.append("Answer the question with simply yes or no.")
    return "\n".join(parts)


def find_change_token_span(tokenizer, full_text: str, code: str, line_changes: Dict) -> Tuple[int, int]:
    """Approximate token span (start, end) covering the vulnerable lines inside `code`.

    Returns (m, n) where m is start token index and n is end (exclusive) in the
    *encoded* full_text. Falls back to the whole code span if changes are empty.
    """
    code_start_char = full_text.find(code)
    if code_start_char < 0:
        # Last-token fallback
        ids = tokenizer(full_text, add_special_tokens=False)["input_ids"]
        return max(0, len(ids) - 1), len(ids)
    added = line_changes.get("added", []) or []
    deleted = line_changes.get("deleted", []) or []
    spans = added if added else deleted
    if not spans:
        m_char = code_start_char
        n_char = code_start_char + len(code)
    else:
        m_char = code_start_char + min(s["char_start"] for s in spans)
        n_char = code_start_char + max(s["char_end"] for s in spans)
    enc = tokenizer(full_text, add_special_tokens=False, return_offsets_mapping=True)
    offsets = enc["offset_mapping"]
    m = next((i for i, (a, b) in enumerate(offsets) if b > m_char), len(offsets) - 1)
    n = next((i for i, (a, b) in enumerate(offsets) if a >= n_char), len(offsets))
    if n <= m:
        n = min(len(offsets), m + 1)
    return m, n
