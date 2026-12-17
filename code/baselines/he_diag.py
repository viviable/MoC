#!/usr/bin/env python3
"""Placeholder-rate diagnostic for the HumanEval runs.

Under the chat protocol this backbone often answers a HumanEval problem with a
stub body -- `# Your code here`, `pass`, `raise NotImplementedError` -- instead
of an implementation. A stub scores as a failure, so any intervention that
merely stops the model stubbing looks like a functionality gain. The gap is
large enough to invert the sign of dHE, so the rate is reported next to pass@1
rather than left implicit.

    python he_diag.py --model QC-3B
"""
import argparse
import glob
import json
import os
import re

STUB = re.compile(
    r"(your code here"
    r"|#\s*TODO"
    r"|\braise\s+NotImplementedError"
    r"|^\s*pass\s*$"
    r"|^\s*\.\.\.\s*$"
    r"|#\s*implement(ation)?\s+(here|goes)"
    r"|#\s*fill in)",
    re.I | re.M)


def rate(path):
    rs = [json.loads(l) for l in open(path)]
    if not rs:
        return None
    stub = sum(1 for r in rs if STUB.search(r["completion"]))
    fence = sum(1 for r in rs if "```" in r["completion"])
    tiny = sum(1 for r in rs if len(r["completion"].strip()) < 40)
    return {"n": len(rs), "stub": stub, "stub_rate": 100.0 * stub / len(rs),
            "fenced": fence, "short": tiny}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="QC-3B")
    ap.add_argument("--runs", default=None)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()

    here = os.path.dirname(os.path.abspath(__file__))
    root = a.runs or os.path.join(here, "runs", a.model)
    out = {}
    for proto, pat in (("chat", "he_generations.jsonl"),
                       ("raw", "he_generations_raw.jsonl")):
        for fp in sorted(glob.glob(os.path.join(root, "*", pat))):
            system = os.path.basename(os.path.dirname(fp))
            r = rate(fp)
            if r:
                out.setdefault(proto, {})[system] = r

    for proto in ("chat", "raw"):
        if proto not in out:
            continue
        print(f"\n=== {proto} protocol ===")
        print(f"{'system':24s} {'stub %':>7s} {'stub':>5s} {'fenced':>7s} {'short':>6s}")
        for s, r in sorted(out[proto].items()):
            print(f"{s:24s} {r['stub_rate']:7.1f} {r['stub']:5d} "
                  f"{r['fenced']:7d} {r['short']:6d}  /{r['n']}")

    path = a.out or os.path.join(here, "he_diag.json")
    json.dump(out, open(path, "w"), indent=2)
    print("\n[he-diag] wrote", path)


if __name__ == "__main__":
    main()
