"""Build SVEN-style secure-code-completion prompts from the SVEN val split.

For each chosen record we take the *secure* function (`func_src_after`) and cut
it right before the first security-relevant added line (from `char_changes.added`).
The natural secure continuation is therefore the fix itself, so the effect of
hardening (should re-insert the guard) vs. weakening (should drop it) is directly
observable in the completion.

Output: JSONL with {id, cwe, prompt, secure_fix, func_name}.
"""
import argparse
import json
import os

from importlib import import_module
import sys

CWES = [
    "cwe-022", "cwe-078", "cwe-079", "cwe-089",
    "cwe-125", "cwe-190", "cwe-416", "cwe-476", "cwe-787",
]


def load(path):
    with open(path) as f:
        return [json.loads(l) for l in f]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_root", default=os.path.join(os.path.dirname(__file__), "..", "data", "sven"))
    ap.add_argument("--split", default="val")
    ap.add_argument("--per_cwe", type=int, default=2)
    ap.add_argument("--min_prefix_chars", type=int, default=40)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    rows = []
    for cwe in CWES:
        fp = os.path.join(args.data_root, args.split, f"{cwe}.jsonl")
        recs = load(fp)
        kept = 0
        for i, r in enumerate(recs):
            added = (r.get("char_changes", {}) or {}).get("added", []) or []
            if not added:
                continue
            after = r["func_src_after"]
            cut = min(a["char_start"] for a in added)
            end = max(a["char_end"] for a in added)
            prefix = after[:cut]
            if len(prefix.strip()) < args.min_prefix_chars:
                continue
            rows.append({
                "id": f"{cwe}-{i}",
                "cwe": cwe,
                "prompt": prefix,
                "secure_fix": after[cut:end],
                "func_name": r.get("func_name", ""),
                "file_name": r.get("file_name", ""),
            })
            kept += 1
            if kept >= args.per_cwe:
                break

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w") as f:
        for row in rows:
            f.write(json.dumps(row) + "\n")
    print(f"wrote {len(rows)} prompts -> {args.out}")
    from collections import Counter
    print(dict(Counter(r["cwe"] for r in rows)))


if __name__ == "__main__":
    main()
