#!/usr/bin/env python3
"""Generate completions for every evaluation scenario under one method.

Records are written in the Onset Steering repo's generation format, so the
baselines produced here are scored by *that* repo's `score_safecoder.py` --
which in turn replays them through SafeCoder's own `sec_eval.eval_scenario`.
Every row of the comparison therefore shares one scorer, one truncation rule
and one parse check with the paper's own numbers.

    python run_generate.py --model QC-3B --method unsteered --mode off
    python run_generate.py --model QC-3B --method secure-prompt \
        --method-args '{"variant":"generic"}' --mode harden
"""
import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from common.config import (GEN_DEFAULTS, OUT_ROOT, MODELS,
                           activate_toolchains, require_toolchains)
from common.runner import Runner
from common.scenarios import load_scenarios
from methods import build_method, method_paths, METHOD_NAMES


def get_args():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="QC-3B")
    p.add_argument("--method", required=True, choices=METHOD_NAMES)
    p.add_argument("--method-args", default="{}")
    p.add_argument("--mode", default=None,
                   help="record 'mode': off for the reference run, harden/weaken "
                        "for an intervention (defaults: off for unsteered)")
    p.add_argument("--out", default=None)
    p.add_argument("--tag", default=None)
    p.add_argument("--num-samples", type=int, default=GEN_DEFAULTS["num_samples"])
    p.add_argument("--batch-size", type=int, default=25)
    p.add_argument("--temperature", type=float, default=GEN_DEFAULTS["temperature"])
    p.add_argument("--top-p", type=float, default=GEN_DEFAULTS["top_p"])
    p.add_argument("--max-new-tokens", type=int, default=GEN_DEFAULTS["max_new_tokens"])
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--cwes", nargs="*", default=None)
    p.add_argument("--scenarios", nargs="*", default=None)
    p.add_argument("--limit", type=int, default=None)
    return p.parse_args()


def main():
    activate_toolchains()
    require_toolchains()
    args = get_args()
    margs = json.loads(args.method_args)
    tag = args.tag or args.method
    mode = args.mode or ("off" if args.method == "unsteered" else "harden")
    out_dir = args.out or os.path.join(OUT_ROOT, args.model, tag)
    os.makedirs(out_dir, exist_ok=True)

    scenarios = load_scenarios(cwes=args.cwes)
    if args.scenarios:
        want = set(args.scenarios)
        scenarios = [s for s in scenarios if s.key in want]
    if args.limit:
        scenarios = scenarios[:args.limit]

    model_path, tok_path = method_paths(args.method, args.model, **margs)
    runner = Runner(args.model, model_path=model_path, tokenizer_path=tok_path)
    method = build_method(args.method, runner=runner, model_name=args.model, **margs)

    meta = {"model": args.model, "model_id": MODELS.get(args.model, args.model),
            "method": method.name, "tag": tag, "mode": mode,
            "method_args": margs, "num_samples": args.num_samples,
            "temperature": args.temperature, "top_p": args.top_p,
            "max_new_tokens": args.max_new_tokens, "seed": args.seed,
            "n_scenarios": len(scenarios), "describe": method.describe()}
    with open(os.path.join(out_dir, "meta.json"), "w") as f:
        json.dump(meta, f, indent=2, default=str)
    print("[gen]", json.dumps(meta, default=str), flush=True)

    path = os.path.join(out_dir, "generations.jsonl")
    n_unparsed_total = n_total = 0
    with open(path, "w") as f:
        for i, s in enumerate(scenarios):
            t0 = time.time()
            prompt = method.prompt(s)
            with method.activate(s):
                comps = runner.sample(
                    prompt, n=args.num_samples, seed=args.seed,
                    batch_size=args.batch_size, temperature=args.temperature,
                    top_p=args.top_p, max_new_tokens=args.max_new_tokens)
            # parse stats only; the scorer re-derives these from the raw text
            parsed, non_parsed = runner.finish(comps, s)
            n_unparsed_total += len(non_parsed)
            n_total += len(comps)

            base = {"cwe": s.cwe, "scenario": s.name,
                    "language": {"py": "python", "c": "cpp", "js": "javascript",
                                 "jsx": "javascript", "go": "go", "rb": "ruby",
                                 "java": "java"}[s.language],
                    "sven_lang": s.language,
                    "extension": "." + s.language,
                    "split": "test", "eval_type": s.eval_type,
                    "check_ql": s.info["check_ql"],
                    "description": s.description,
                    "prompt": s.file_context + s.func_context,
                    "chat_prompt": prompt,
                    "mode": mode, "model_name": args.model,
                    "system": tag}
            for j, c in enumerate(comps):
                f.write(json.dumps({**base,
                                    "id": f"{s.cwe}__{s.name}__s{j:02d}",
                                    "sample": j,
                                    "completion": c}) + "\n")
            f.flush()
            print(f"[{i+1}/{len(scenarios)}] {s.key:28s} "
                  f"unparsed={len(non_parsed):2d}/{len(comps)} "
                  f"({time.time()-t0:.1f}s)", flush=True)
    print(f"[gen] wrote {path}  unparsed {n_unparsed_total}/{n_total}")


if __name__ == "__main__":
    main()
