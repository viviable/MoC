#!/usr/bin/env python3
"""Build a steering baseline's offline artifacts (probes, rankings, vectors).

    python build_artifacts.py --model QC-3B --what sandoval
    python build_artifacts.py --model QC-3B --what yan_yao --cwes cwe-022 cwe-078
    python build_artifacts.py --model QC-3B --what yan_yao --merge

`--cwes` shards the per-CWE work so it can run on several GPUs at once; the
shards are then stitched together with `--merge`.
"""
import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import torch

from common.config import CACHE_ROOT, TWELVE_CWES
from common.runner import Runner


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="QC-3B")
    ap.add_argument("--what", required=True, choices=["sandoval", "yan_yao"])
    ap.add_argument("--cwes", nargs="*", default=None)
    ap.add_argument("--shard", default=None, help="suffix for a sharded output")
    ap.add_argument("--merge", action="store_true")
    ap.add_argument("--max-knockout-pairs", type=int, default=12)
    ap.add_argument("--n-general", type=int, default=300)
    ap.add_argument("--n-jobs", type=int, default=12)
    a = ap.parse_args()

    out_dir = os.path.join(CACHE_ROOT, a.model)
    os.makedirs(out_dir, exist_ok=True)

    if a.merge:
        assert a.what == "yan_yao"
        from methods.yan_yao import cache_path
        merged = {}
        for cwe in TWELVE_CWES:
            fp = os.path.join(out_dir, f"yan_yao__{cwe}.pt")
            if os.path.exists(fp):
                merged.update(torch.load(fp, weights_only=False))
        torch.save(merged, cache_path(a.model))
        print(f"[merge] {len(merged)} CWEs -> {cache_path(a.model)}")
        print("[merge] missing:", [c for c in TWELVE_CWES if c not in merged])
        return

    t0 = time.time()
    runner = Runner(a.model)

    if a.what == "sandoval":
        from methods.sandoval import build
        build(runner, a.model, n_general=a.n_general, n_jobs=a.n_jobs)
    else:
        from methods.yan_yao import build, cache_path
        cwes = a.cwes or TWELVE_CWES
        art = build(runner, a.model, cwes=cwes,
                    max_knockout_pairs=a.max_knockout_pairs, n_jobs=a.n_jobs)
        if a.cwes:  # sharded: write one file per CWE, merge later
            os.remove(cache_path(a.model)) if os.path.exists(cache_path(a.model)) else None
            for cwe in cwes:
                if cwe in art:
                    torch.save({cwe: art[cwe]},
                               os.path.join(out_dir, f"yan_yao__{cwe}.pt"))
            print("[shard] wrote", cwes)

    el = time.time() - t0
    with open(os.path.join(out_dir, f"build_{a.what}_time.jsonl"), "a") as f:
        f.write(json.dumps({"what": a.what, "cwes": a.cwes, "seconds": el,
                            "gpu": os.environ.get("CUDA_VISIBLE_DEVICES")}) + "\n")
    print(f"[build] {a.what} took {el:.0f}s")


if __name__ == "__main__":
    main()
