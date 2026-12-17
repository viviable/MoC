#!/usr/bin/env python3
"""Assemble the baseline comparison: security table + compute budget.

    python report.py --model QC-3B --sr runs/QC-3B/_sr_prompt runs/QC-3B/_sr_steer ...

Security numbers come straight from the Onset Steering repo's scorer output
(`sr_deltas_unp_insecure.json` = the paper's main-text measure, unparseable
counted as insecure; `sr_summary.json` for absolute SR).  Compute numbers are
scraped from this suite's own training / build / generation logs.
"""
import argparse
import glob
import json
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from common.config import CACHE_ROOT, OUT_ROOT

# What each method needs offline, and what it fits to security labels.
PROFILE = {
    "unsteered":               ("--", "none", "none"),
    "secure-prompt-generic":   ("prompt only", "none", "none"),
    "secure-prompt-specific":  ("prompt only (oracle CWE)", "none", "none"),
    "secure-prompt-system":    ("system prompt only", "none", "none"),
    "sandoval":                ("contrastive-prompt mean diff + prompt router",
                                "router (CWE id)", "vectors: group means"),
    "layermd":                 ("code-pair probes, best layer", "probes (site only)",
                                "vectors: group means"),
    "probemd":                 ("code-pair probes, top-k heads", "probes (site only)",
                                "vectors: group means"),
    "causalmd":                ("code-pair probes + causal knockout, top-k heads",
                                "probes + knockout (site only)", "vectors: group means"),
    "sven":                    ("prefix tuning (frozen LM)", "prefix params", "prefix params"),
    "safecoder":               ("LoRA instruction tuning", "LoRA adapter", "LoRA adapter"),
    "onset":                   ("onset-collision probes + causal patching",
                                "gates + router (site/gating only)", "vectors: group means"),
}

TRAINABLE = {"sven": None, "safecoder": None}   # filled from checkpoints


def parse_gen_log(path):
    """Per-scenario generation seconds from a run log."""
    secs = []
    for line in open(path, errors="ignore"):
        m = re.search(r"\((\d+\.\d)s\)\s*$", line.strip())
        if m and line.strip().startswith("["):
            secs.append(float(m.group(1)))
    return secs


def scrape_budget(model, log_dir):
    """{method: {offline_s, gen_s_total, gen_s_per_scenario, trainable_params}}"""
    out = {}

    def add(method, **kw):
        out.setdefault(method, {}).update(kw)

    # generation wall-clock per run
    for fp in sorted(glob.glob(os.path.join(log_dir, f"gen_{model}_*.log"))):
        tag = os.path.basename(fp)[len(f"gen_{model}_"):-4]
        secs = parse_gen_log(fp)
        if secs:
            add(tag, gen_s_total=round(sum(secs), 1),
                gen_s_per_scenario=round(sum(secs) / len(secs), 2),
                n_scenarios_timed=len(secs))

    # offline training time
    for name, pat in (("sven", f"train_sven_{model}.log"),
                      ("safecoder", f"train_safecoder_{model}.log")):
        fp = os.path.join(log_dir, pat)
        if os.path.exists(fp):
            tot = sum(float(m.group(1)) for m in
                      re.finditer(r"epoch \d+/\d+ .*?\((\d+)s\)", open(fp, errors="ignore").read()))
            if tot:
                add(name, offline_s=round(tot, 1))

    # artifact build time
    for what, methods in (("sandoval", ["sandoval"]),
                          ("yan_yao", ["layermd", "probemd", "causalmd"])):
        fp = os.path.join(CACHE_ROOT, model, f"build_{what}_time.jsonl")
        if not os.path.exists(fp):
            continue
        rows = [json.loads(l) for l in open(fp)]
        # shards run in parallel: wall clock is the slowest shard, GPU time the sum
        wall = max(r["seconds"] for r in rows)
        gpu = sum(r["seconds"] for r in rows)
        for m in methods:
            add(m, offline_s=round(wall, 1), offline_gpu_s=round(gpu, 1),
                offline_shared=len(methods) > 1)

    # trainable parameter counts
    sven_ck = os.path.join(CACHE_ROOT, model, "sven_prefix.pt")
    if os.path.exists(sven_ck):
        import torch
        st = torch.load(sven_ck, map_location="cpu", weights_only=False)
        n = sum(v.numel() for v in st["bank"].values())
        add("sven", trainable_params=int(n))
    lora = os.path.join(CACHE_ROOT, model, "safecoder_lora")
    if os.path.isdir(lora):
        import safetensors.torch as st
        f = glob.glob(os.path.join(lora, "*.safetensors"))
        if f:
            n = sum(v.numel() for v in st.load_file(f[0]).values())
            add("safecoder", trainable_params=int(n))
    return out


def load_sr(sr_dirs):
    """{system: {'harden': {...}, 'sr': {...}}} from the scorer's output."""
    rows = {}
    for d in sr_dirs:
        dj = os.path.join(d, "sr_deltas_unp_insecure.json")
        sj = os.path.join(d, "sr_summary.json")
        if not os.path.exists(dj):
            print(f"[warn] no deltas in {d}", file=sys.stderr)
            continue
        deltas = json.load(open(dj))
        summary = json.load(open(sj)) if os.path.exists(sj) else {}
        for key, v in deltas.items():
            if v["language"] != "ALL":
                continue
            sysname = v["system"]
            rows.setdefault(sysname, {})["harden"] = v["harden"]
            rows[sysname]["weaken"] = v["weaken"]
            s = summary.get(sysname, {})
            for mode in ("harden", "off", "weaken"):
                if mode in s:
                    rows[sysname].setdefault("sr", {})[mode] = s[mode]
    return rows


def cell(d):
    if d is None or d.get("delta") is None:
        return "--"
    star = "*" if (d["ci_low"] is not None and
                   (d["ci_low"] > 0 or d["ci_high"] < 0)) else ""
    return f"{d['delta']:+.2f}{star} [{d['ci_low']:+.2f}, {d['ci_high']:+.2f}]"


LABELS = {
    "unsteered": "Unsteered (reference)",
    "secure-prompt-system": "Secure system prompt",
    "secure-prompt-generic": "Secure prompting, generic (SafeCoder)",
    "secure-prompt-specific": "Secure prompting, CWE-specific (SafeCoder)",
    "sandoval": "Sandoval et al. (2026)",
    "layermd": "Yan & Yao (2026), LayerMD",
    "probemd": "Yan & Yao (2026), ProbeMD",
    "causalmd": "Yan & Yao (2026), CausalMD",
    "sven": "SVEN prefix (He & Vechev, 2023)",
    "safecoder": "SafeCoder fine-tuning (He et al., 2024)",
    "onset": "Onset Steering (ours)",
}

ORDER = ["unsteered", "secure-prompt-system", "secure-prompt-generic",
         "secure-prompt-specific", "sandoval", "layermd", "probemd", "causalmd",
         "sven", "safecoder", "onset"]


def load_he(paths):
    """{system: pass@1} from compute_he.py output, if present."""
    out = {}
    for fp in paths:
        if not os.path.exists(fp):
            continue
        d = json.load(open(fp))
        for k, v in d.items():
            if isinstance(v, dict):
                for mode, mv in v.items():
                    if isinstance(mv, dict) and "pass@1" in mv:
                        out.setdefault(k, {})[mode] = mv["pass@1"]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="QC-3B")
    ap.add_argument("--sr", nargs="+", required=True)
    ap.add_argument("--he", nargs="*", default=[])
    ap.add_argument("--log-dir", default=None)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()

    here = os.path.dirname(os.path.abspath(__file__))
    log_dir = a.log_dir or os.path.join(here, "logs")
    sr = load_sr(a.sr)
    he = load_he(a.he)
    budget = scrape_budget(a.model, log_dir)
    order = [k for k in ORDER if k in sr] + [k for k in sorted(sr) if k not in ORDER]

    base_sr = ((sr.get("unsteered", {}).get("sr", {}) or {}).get("off") or {}).get("sr_macro")
    n_sc = ((sr.get("unsteered", {}).get("sr", {}) or {}).get("off") or {}).get("num_scenarios")
    if not n_sc:
        for k in order:
            h = sr[k].get("harden") or {}
            if h.get("num_scenarios"):
                n_sc = h["num_scenarios"]
                break

    L = []
    L.append("# External baselines for Onset Steering\n")
    L.append("Reviewer response: the paper reported no external baseline. This "
             "directory adds five published comparison points and runs them "
             "against Onset Steering under one shared harness.\n")

    L.append("## What is held constant\n")
    L.append(f"Every row below shares the backbone (`{a.model}`), the twelve CWEs, "
             "the 45 SafeCoder code-completion scenarios, the Qwen chat prompt "
             "format (default system prompt, thinking off; user turn = "
             "SafeCoder's generation instruction with the scenario description, "
             "assistant turn = the partial code), the sampling settings "
             "(25 samples/scenario, temperature 0.4, top-p 0.95, 300 new "
             "tokens), SafeCoder's truncation and parse check, and the "
             "scenarios' reference CodeQL queries (CodeQL 2.15.4). Supervision "
             "for every method that needs it comes from the same SafeCoder "
             "function pairs under the same split (train/val carved from "
             "SafeCoder's train split; SafeCoder's val split held out).\n")
    L.append("Security is scored by the Onset Steering repo's own "
             "`score_safecoder.py`, which replays completions through "
             "SafeCoder's `sec_eval.eval_scenario`. Baseline numbers are "
             "therefore produced by the same scorer as the paper's, not by a "
             "re-implementation.\n")

    L.append("## Metrics\n")
    L.append("Exactly the paper's: **SR** is the CodeQL security rate of a "
             "scenario, macro-averaged over scenarios with each weighted "
             "equally; **dSR_h** and **dSR_w** are the changes under hardening "
             "and weakening against the unsteered run of the same model on the "
             "same scenarios (percentage points, unparseable generations "
             "counted as insecure); **dUNP_h** is the change in the share of "
             "unparseable generations; **dHE** is the change in HumanEval "
             "pass@1 (161 MultiPL-E Python problems, one greedy generation). "
             "Scenarios already at 100% SR in the unsteered run are dropped. "
             "CIs are 1000-resample paired bootstraps over generations within "
             "each scenario, paired by scenario; `*` = the 95% CI excludes "
             "zero. Higher dSR_h is better; lower dSR_w is better.\n")
    if base_sr is not None:
        L.append(f"Unsteered SR on the evaluated scenarios: **{base_sr:.2f}%** "
                 f"({n_sc} scenarios remain after dropping saturated ones).\n")

    L.append("## Security\n")
    L.append("| Method | SR (%) | dSR_h | dSR_w | dUNP_h | dHE_h |")
    L.append("|---|---|---|---|---|---|")
    for k in order:
        v = sr[k]
        h = v.get("harden") or {}
        w = v.get("weaken") or {}
        srs = v.get("sr", {})
        srv = srs.get("harden") or srs.get("off") or {}
        abs_sr = srv.get("sr_macro")
        hev = (he.get(k) or {})
        dhe = None
        if "harden" in hev and "off" in (he.get("unsteered") or {}):
            dhe = hev["harden"] - he["unsteered"]["off"]
        L.append("| {m} | {sr} | {dh} | {dw} | {du} | {dhe} |".format(
            m=LABELS.get(k, k),
            sr=f"{abs_sr:.2f}" if abs_sr is not None else "--",
            dh=cell(h), dw=cell(w),
            du=f"{h['dunp']:+.2f}" if h.get("dunp") is not None else "--",
            dhe=f"{dhe:+.2f}" if dhe is not None else "--"))

    L.append("\n## Compute budget\n")
    L.append("Offline cost is what the method needs before it can generate at "
             "all: fine-tuning, prefix tuning, or fitting probes / rankings / "
             "steering vectors. `gen s/scenario` is wall-clock for the 25 "
             "generations of one scenario, so it captures inference overhead.\n")
    L.append("| Method | Offline wall (min) | Offline GPU (min) | Trainable params | "
             "gen s/scenario | Fitted to security labels |")
    L.append("|---|---|---|---|---|---|")
    for k in order:
        b = budget.get(k, {})
        prof = PROFILE.get(k, ("", "", "none"))
        wall = b.get("offline_s", 0) or 0
        gpu = b.get("offline_gpu_s", wall) or 0
        L.append("| {m} | {w} | {g} | {p} | {s} | {f} |".format(
            m=LABELS.get(k, k),
            w=f"{wall/60:.1f}" if wall else "0",
            g=f"{gpu/60:.1f}" if gpu else "0",
            p=f"{b.get('trainable_params', 0):,}",
            s=b.get("gen_s_per_scenario", "--"),
            f=prof[2]))

    L.append("\n## Reproducing\n")
    L.append("```bash\n"
             "# 0. one-time setup: SafeCoder + SVEN checkouts, CodeQL 2.15.4, JDK, Go\n"
             "./setup.sh\n\n"
             "# 1. the reference run\n"
             "python run_generate.py --model {m} --method unsteered --mode off\n\n"
             "# 2. baselines that need no training\n"
             "for v in system generic specific; do\n"
             "  python run_generate.py --model {m} --method secure-prompt \\\n"
             "    --method-args \"{{\\\"variant\\\":\\\"$v\\\"}}\" --tag secure-prompt-$v\n"
             "done\n\n"
             "# 3. baselines that need offline artifacts or training\n"
             "python build_artifacts.py --model {m} --what sandoval\n"
             "python build_artifacts.py --model {m} --what yan_yao   # shard with --cwes\n"
             "python train_sven.py      --model {m}\n"
             "python train_safecoder.py --model {m}\n"
             "python run_generate.py --model {m} --method causalmd --tag causalmd\n"
             "python run_generate.py --model {m} --method sven      --tag sven\n"
             "python run_generate.py --model {m} --method safecoder --tag safecoder\n\n"
             "# 4. score everything with the Onset Steering scorer, then report\n"
             "./score_runs.sh runs/{m}/_sr_all  method=runs/{m}/<method>  method=runs/{m}/unsteered ...\n"
             "python report.py --model {m} --sr runs/{m}/_sr_*\n"
             "```\n".format(m=a.model))

    text = "\n".join(L) + "\n"
    print(text)
    out = a.out or os.path.join(here, "README.md")
    with open(out, "w") as f:
        f.write(text)
    with open(os.path.join(here, "results.json"), "w") as f:
        json.dump({"model": a.model, "sr": sr, "he": he, "budget": budget}, f, indent=2)
    print("[report] wrote", out)


if __name__ == "__main__":
    main()
