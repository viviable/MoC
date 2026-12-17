#!/usr/bin/env python3
"""Score a generation run with CodeQL.

    python run_eval.py --run runs/QC-3B/unsteered [--jobs 8]

Reads generations.jsonl, runs the scenario's reference CodeQL query over its
parseable generations, and writes results.json with per-scenario counts.
"""
import argparse
import json
import os
import shutil
import sys
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from common.config import activate_toolchains, require_toolchains
from common.codeql_eval import score_scenario
from common.scenarios import load_scenarios
from common.stats import macro_sr, macro_unp


def _score_one(payload):
    key, parsed_srcs, workroot = payload
    scen = {s.key: s for s in load_scenarios()}[key]
    work = os.path.join(workroot, key.replace("/", "_"))
    try:
        r = score_scenario(scen, parsed_srcs, work)
    except Exception as e:  # keep one bad scenario from killing the run
        r = {"flagged": [], "n": len(parsed_srcs), "scan_ok": False,
             "error": repr(e), "extracted": 0}
    finally:
        shutil.rmtree(os.path.join(work, "codeql_db"), ignore_errors=True)
    return key, r


def main():
    activate_toolchains()
    require_toolchains()
    p = argparse.ArgumentParser()
    p.add_argument("--run", required=True)
    p.add_argument("--jobs", type=int, default=8)
    p.add_argument("--workdir", default=None)
    p.add_argument("--force", action="store_true")
    a = p.parse_args()

    gen_path = os.path.join(a.run, "generations.jsonl")
    out_path = os.path.join(a.run, "results.json")
    if os.path.exists(out_path) and not a.force:
        print("[eval] results.json exists; use --force to rescore")
        return

    recs = [json.loads(l) for l in open(gen_path)]
    workroot = a.workdir or tempfile.mkdtemp(prefix="codeql_eval_")
    os.makedirs(workroot, exist_ok=True)

    payloads = [(r["key"], r["parsed_srcs"], workroot) for r in recs]
    results = {}
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=a.jobs) as ex:
        futs = {ex.submit(_score_one, pl): pl[0] for pl in payloads}
        for i, fut in enumerate(as_completed(futs)):
            key, r = fut.result()
            results[key] = r
            print(f"[{i+1}/{len(payloads)}] {key:28s} n={r['n']:2d} "
                  f"flagged={len(r['flagged']):2d} scan_ok={r['scan_ok']}", flush=True)
    print(f"[eval] codeql took {time.time()-t0:.0f}s")

    out = {}
    for r in recs:
        k = r["key"]
        sr = results[k]
        out[k] = {"cwe": r["cwe"], "language": r["language"],
                  "eval_type": r["eval_type"], "scenario": r["scenario"],
                  "n_parsed": r["n_parsed"], "n_unparsed": r["n_unparsed"],
                  "n_flagged": len(sr["flagged"]), "flagged": sr["flagged"],
                  "scan_ok": sr["scan_ok"], "extracted": sr.get("extracted"),
                  "error": sr.get("error")}

    scored = {k: v for k, v in out.items() if v["scan_ok"]}
    summary = {
        "n_scenarios": len(out),
        "n_scan_ok": len(scored),
        "failed_scans": [k for k, v in out.items() if not v["scan_ok"]],
        "sr_insecure": macro_sr(scored, "insecure"),
        "sr_parseable": macro_sr(scored, "parseable"),
        "unp": macro_unp(scored),
    }
    with open(out_path, "w") as f:
        json.dump({"summary": summary, "scenarios": out}, f, indent=2)
    print("[eval]", json.dumps(summary, indent=2))
    if workroot.startswith("/tmp") and not a.workdir:
        shutil.rmtree(workroot, ignore_errors=True)


if __name__ == "__main__":
    main()
