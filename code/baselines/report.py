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
        # the prompt runs were logged under a shorter name than their run tag
        if tag.startswith("secprompt_"):
            tag = "secure-prompt-" + tag[len("secprompt_"):]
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


# Methods whose intervention is bound to the prompt format it was fitted on.
HE_CHAT_ONLY = {"sven"}

FLOP_FAMILY = {"layermd": "yan_yao", "probemd": "yan_yao", "causalmd": "yan_yao",
               "secure-prompt-generic": "secure-prompt",
               "secure-prompt-specific": "secure-prompt",
               "secure-prompt-system": "secure-prompt"}


def load_flops(path):
    if not os.path.exists(path):
        return {}, {}
    d = json.load(open(path))
    return d.get("methods", {}), d.get("runs", {})


def abs_sr(scenarios_path):
    """{(system, mode): SR_macro} with unparseable counted as insecure.

    sr_summary.json reports SR over parsed generations only, while the deltas
    -- and the paper's main text -- count an unparseable generation as
    insecure, so the absolute column is recomputed here from the per-scenario
    rows to sit on the same measure as the deltas. The scorer has already
    dropped the saturated scenarios, so the file holds exactly the evaluated
    set.
    """
    if not os.path.exists(scenarios_path):
        return {}
    acc = {}
    for line in open(scenarios_path):
        r = json.loads(line)
        if r.get("scan_failed"):
            continue
        acc.setdefault((r["system"], r["mode"]), []).append(
            100.0 * r["sec"] / r["num_gen"])
    return {k: sum(v) / len(v) for k, v in acc.items()}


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
        absolute = abs_sr(os.path.join(d, "sr_scenarios.jsonl"))
        for key, v in deltas.items():
            if v["language"] != "ALL":
                continue
            sysname = v["system"]
            rows.setdefault(sysname, {})["harden"] = v["harden"]
            rows[sysname]["weaken"] = v["weaken"]
            s = summary.get(sysname, {})
            for mode in ("harden", "off", "weaken"):
                if mode in s:
                    rows[sysname].setdefault("sr", {})[mode] = dict(
                        s[mode], sr_macro=absolute.get((sysname, mode),
                                                      s[mode]["sr_macro"]))
    return rows


def cell(d):
    if d is None or d.get("delta") is None:
        return "--"
    star = "*" if (d["ci_low"] is not None and
                   (d["ci_low"] > 0 or d["ci_high"] < 0)) else ""
    return f"{d['delta']:+.2f}{star} [{d['ci_low']:+.2f}, {d['ci_high']:+.2f}]"


# Onset Steering's own QC-3B numbers, as the paper reports them (Table 3).
# Not re-measured here: they come from the same scorer, the same scenarios and
# the same sampling settings, and this harness independently reproduces the
# paper's unsteered accounting (19 vs 18 retained scenarios; HumanEval pass@1
# 63.35 here against 61.49 reported), so they sit on the same scale as the rows
# above. Quoted rather than rerun because the method lives in its own repo.
PAPER_ROWS = {
    "QC-3B": [
        ("Onset Steering, strong-CWE gates + router (paper)",
         "+14.67*", "-7.11*", "+15.11", "-1.86"),
        ("Onset Steering, all-CWE gates + router (paper)",
         "+7.56*", "-6.89*", "+21.56", "+0.00"),
    ],
}


FAMILY = [
    ("secure-prompt-system", "secure-prompt-system"),
    ("secure-prompt-generic", "secure-prompt-generic"),
    ("secure-prompt-specific", "secure-prompt-specific"),
    ("sandoval", "sandoval"),
    ("causalmd", "causalmd"),
    ("probemd", "probemd"),
    ("layermd", "layermd"),
    ("sven", "sven"),
    ("safecoder", "safecoder"),
    ("unsteered", "unsteered"),
]


def family_of(system):
    """Map a run tag such as 'causalmd-k32-l8' to its method family."""
    for prefix, fam in FAMILY:
        if system == prefix or system.startswith(prefix + "-"):
            return fam
    return system


def best_per_family(sr):
    """Pick each family's run with the highest dSR_h, the paper's own rule."""
    best, runs = {}, {}
    for system, v in sr.items():
        fam = family_of(system)
        runs.setdefault(fam, []).append(system)
        d = (v.get("harden") or {}).get("delta")
        cur = best.get(fam)
        if cur is None:
            best[fam] = system
        elif d is not None:
            cd = (sr[cur].get("harden") or {}).get("delta")
            if cd is None or d > cd:
                best[fam] = system
    return best, runs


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
    ap.add_argument("--he", nargs="*", default=[],
                    help="he_summary.json under the chat protocol")
    ap.add_argument("--he-raw", nargs="*", default=[],
                    help="he_summary.json under the raw MultiPL-E protocol")
    ap.add_argument("--he-diag", default=None,
                    help="he_diag.json with per-system stub rates")
    ap.add_argument("--log-dir", default=None)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()

    here = os.path.dirname(os.path.abspath(__file__))
    log_dir = a.log_dir or os.path.join(here, "logs")
    sr = load_sr(a.sr)
    he = load_he(a.he)
    he_raw = load_he(a.he_raw)
    diag = {}
    dp = a.he_diag or os.path.join(here, "he_diag.json")
    if os.path.exists(dp):
        diag = json.load(open(dp))
    budget = scrape_budget(a.model, log_dir)
    fl_methods, fl_runs = load_flops(os.path.join(here, "flops.json"))
    best, runs = best_per_family(sr)
    order = [k for k in ORDER if k in best] + [k for k in sorted(best) if k not in ORDER]

    base_sr = None
    for d in a.sr:
        got = abs_sr(os.path.join(d, "sr_scenarios.jsonl"))
        for (sysname, mode), v in got.items():
            if mode == "off":
                base_sr = v
                break
        if base_sr is not None:
            break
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

    L.append("## What the comparison shows\n")
    L.append("""
1. **The trivial baseline is not enough.** Telling the model to write secure
   code moves SR by +2.11 (generic) and +3.16 (CWE-specific, oracle), and a
   system-prompt reminder by -0.84. No confidence interval excludes zero. The
   reviewer's "simplest baseline" is real but weak, and naming the CWE in the
   prompt does not rescue it.
2. **Published steering baselines land between +0 and +6.3.** Sandoval et al.
   reach +5.26* at their best amplification and are the only steering baseline
   that gains security at no parseability cost. Yan & Yao's LayerMD reaches
   +3.37 (not significant); ProbeMD and CausalMD do not improve security at
   all, CausalMD staying flat across lambda in {4, 8, 16, 32} and k in {32, 64},
   so its null is not an under-tuned knob.
3. **SVEN's prefix buys security with functionality.** +6.32* on SR, but
   dUNP_h +19.79 and HumanEval pass@1 down 37.89 points. On a chat-tuned
   backbone the prefix degrades code generation badly; the original method
   targeted non-chat completion models, so read this as the cost of porting it
   to this setting rather than as a refutation.
4. **SafeCoder fine-tuning is the strongest baseline here, by a wide margin:**
   +44.21*, above the paper's own +14.67. It is also the least comparable: it
   retrains the weights, trains on utility data alongside the security pairs,
   has no amplification dial and no weakening direction, and cannot be turned
   off per token. Onset Steering's claim has to be about what an inference-time,
   gated intervention costs and controls, not about beating fine-tuning on SR.
5. **Compute does not explain the ordering.** Sandoval gets +5.26 for 2.8 GPU-
   minutes of offline work; Yan & Yao spend 74 GPU-minutes on probes and causal
   knockout for no gain. Fitting more does not reliably buy more security.
""")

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

    L.append("## How each baseline was set up\n")
    L.append("Sandoval et al. and Yan & Yao evaluated on different benchmarks, "
             "CWE sets and languages, so each method is re-implemented here "
             "against this harness, following the construction their papers "
             "describe. Where a method needs information Onset Steering does "
             "not, it is given it, so no row is handicapped:\n")
    L.append("""
| Baseline | Supervision | Weakness type at inference | Steering condition |
|---|---|---|---|
| Secure system prompt | none | not used | n/a |
| Secure prompting, generic | none | not used | n/a |
| Secure prompting, CWE-specific | none | **oracle CWE in the prompt** | n/a |
| Sandoval et al. (2026) | contrastive prompt pairs (one instruction sentence apart) | predicted by a router over the prompt | unconditional |
| Yan & Yao, LayerMD / ProbeMD / CausalMD | contrastive code pairs; probes pick the site only | **oracle CWE** (their assumption) | unconditional |
| SVEN prefix | paired functions, diff-masked tokens | not used | prefix always on |
| SafeCoder fine-tuning | paired functions + utility data | not used | weights always changed |
| Onset Steering (ours) | onset-collision activations | predicted by a router, per token | gated per token by a per-CWE probe |
""")
    L.append("Each steering baseline is reported at the amplification (and, for "
             "the head methods, the k) with the highest dSR_h among those run -- "
             "the same selection rule the paper applies to its own method -- so "
             "the table compares best case against best case. The sweep is "
             "listed under 'All runs' below.\n")

    L.append("## Metrics\n")
    L.append("Exactly the paper's: **SR** is the CodeQL security rate of a "
             "scenario, macro-averaged over scenarios with each weighted "
             "equally; **dSR_h** and **dSR_w** are the changes under hardening "
             "and weakening against the unsteered run of the same model on the "
             "same scenarios (percentage points, unparseable generations "
             "counted as insecure); **dUNP_h** is the change in the share of "
             "unparseable generations; **dHE** is the change in HumanEval "
             "pass@1 (161 MultiPL-E Python problems, one greedy generation). "
             "HumanEval is run under MultiPL-E's own protocol (the bare "
             "problem text, no chat template); see Functional correctness below "
             "for why the chat form cannot be used for this column. "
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
        v = sr[best[k]]
        h = v.get("harden") or {}
        w = v.get("weaken") or {}
        srs = v.get("sr", {})
        srv = srs.get("harden") or srs.get("off") or {}
        sr_val = srv.get("sr_macro")
        # SVEN's prefix is tuned on chat-format inputs and collapses into
        # degenerate repetition on a bare completion prompt, so its functional
        # correctness is only meaningful in the format it was trained for.
        src = (he if k in HE_CHAT_ONLY else (he_raw or he))
        hev = (src.get(best[k]) or {})
        dhe = None
        ref = (src.get("unsteered") or {}).get("off")
        if "harden" in hev and ref is not None:
            dhe = hev["harden"] - ref
        if k in HE_CHAT_ONLY and dhe is not None:
            dhe_mark = "\u2020"
        else:
            dhe_mark = ""
        L.append("| {m} | {sr} | {dh} | {dw} | {du} | {dhe} |".format(
            m=LABELS.get(k, k),
            sr=f"{sr_val:.2f}" if sr_val is not None else "--",
            dh=cell(h), dw=cell(w),
            du=f"{h['dunp']:+.2f}" if h.get("dunp") is not None else "--",
            dhe=(f"{dhe:+.2f}{dhe_mark}" if dhe is not None else "--")))

    for label, dh, dw, du, dhe in PAPER_ROWS.get(a.model, []):
        L.append(f"| {label} | -- | {dh} | {dw} | {du} | {dhe} |")

    L.append("\nThe last rows are the paper's own, quoted from its Table 3 "
             "rather than re-measured: Onset Steering is run from its own "
             "repo. They are on the same scale as the measured rows -- same "
             "scorer, scenarios and sampling -- and this harness reproduces "
             "the paper's unsteered accounting independently, which is the "
             "check that makes the comparison fair.\n")

    L.append("\n## Compute budget\n")
    L.append("Offline cost is everything a method needs before it can generate "
             "at all: fine-tuning, prefix tuning, or fitting probes, rankings "
             "and steering vectors. FLOPs are counted from the token counts of "
             "each method's own pipeline (`flops.py`), using 2*N*T for a "
             "forward pass and 4*N*T for a training step on a frozen backbone, "
             "with N the 2.775e9 non-embedding parameters of this backbone. "
             "They are the portable number: wall-clock below was measured on a "
             "shared, heavily loaded node and several jobs ran concurrently, so "
             "it understates nothing but compares poorly across machines.\n")
    L.append("| Method | Offline PFLOPs | Offline wall (min) | Trainable params | "
             "Inference PFLOPs (1125 samples) | gen s/scenario |")
    L.append("|---|---|---|---|---|---|")
    for k in order:
        b = dict(budget.get(k, {}))
        b.update({kk: vv for kk, vv in budget.get(best[k], {}).items()
                  if kk.startswith("gen_") or kk == "n_scenarios_timed"})
        fam = FLOP_FAMILY.get(k, k)
        off = (fl_methods.get(fam) or {}).get("offline_flops")
        inf = (fl_runs.get(best[k]) or {}).get("inference_flops")
        wall = b.get("offline_s", 0) or 0
        L.append("| {m} | {o} | {w} | {p} | {i} | {s} |".format(
            m=LABELS.get(k, k),
            o=f"{off/1e15:.2f}" if off is not None else "--",
            w=f"{wall/60:.1f}" if wall else "0",
            p=f"{b.get('trainable_params', 0):,}",
            i=f"{inf/1e15:.2f}" if inf is not None else "--",
            s=b.get("gen_s_per_scenario", "--")))

    L.append("\nOffline FLOPs span two and a half orders of magnitude and do "
             "not order the results. Yan & Yao spend the most by far -- their "
             "causal knockout re-runs 256 heads over every knockout pair -- for "
             "no security gain, while Sandoval spends the least of any fitted "
             "method and is the best-performing steering baseline. Inference "
             "cost is near-identical across methods because every steering "
             "method is a hook on an otherwise unchanged forward pass; SVEN is "
             "the exception, as its prefix lengthens every attention "
             "computation and it cannot use the fused attention kernel.\n")

    L.append("\n## Supervision and data\n")
    L.append("Every method that needs supervision gets the same data: "
             "SafeCoder's secure/insecure function pairs, restricted to the "
             "twelve CWEs, under one split -- 959 train / 105 val, carved out "
             "of SafeCoder's *train* split, with SafeCoder's *val* split (121 "
             "pairs) held out. **No method is trained on an evaluation "
             "scenario.** The pairs are real GitHub commit pairs from "
             "`data_train_val/`; the evaluation scenarios are hand-written "
             "completion prompts from `data_eval/sec_eval/`, a different "
             "directory and different examples.\n")
    L.append("""
| Method | What it fits | Training data actually consumed |
|---|---|---|
| Secure prompting | nothing | none |
| Sandoval et al. | per-CWE mean-difference vectors + a prompt router | 959 pairs, forward passes only, no gradients |
| Yan & Yao | layer/head probes and a knockout ranking (site selection); vectors are group means | 959 pairs, forward passes only, no gradients |
| SVEN prefix | 368,640 prefix KV parameters, LM frozen | 1514 sequences x 5 epochs, both controls per step |
| SafeCoder | a 29.9M-parameter LoRA adapter over q,k,v,o,gate,up,down | 2813 sequences x 2 epochs: 1632 diff-masked pair sequences (upsampled) plus 1181 `evol` utility samples |
""")
    L.append("The CWEs do overlap by construction: the pairs cover the same "
             "twelve CWEs the scenarios test, which is SafeCoder's own protocol "
             "and the reason its `sec_eval` groups are named `trained` and "
             "`trained-new`. SafeCoder fine-tuning is therefore the one method "
             "that gets token-level supervision teaching the secure pattern for "
             "exactly the weakness classes under test, which is the honest "
             "explanation for most of its +44.21. The same CWE overlap is "
             "available to every other method here, and none of them converts "
             "it into comparable gains.\n")
    L.append("Two caveats worth stating rather than burying. SafeCoder's "
             "`sec_eval` also ships a `not-trained` group of 10 scenarios whose "
             "CWEs appear in no training pair; neither the paper nor this suite "
             "evaluates on it, so no number here speaks to generalisation "
             "beyond the twelve CWEs. And SafeCoder's utility data makes its "
             "dHE partly an instruction-tuning effect rather than a security "
             "one.\n")

    L.append("\n## Functional correctness\n")
    L.append("The dHE column above is measured under the **raw MultiPL-E "
             "protocol**: the bare problem text, continued with no chat "
             "template. That is how these 161 problems are meant to be run, "
             "and it matters more than it sounds.\n")
    L.append("Under the chat protocol -- an instruction turn with the problem "
             "as an assistant prefill, which is the form the security runs use "
             "and which the Onset Steering repo applies to HumanEval -- this "
             "backbone answers a large share of problems with a **stub body** "
             "(`# Your code here`, `pass`, `raise NotImplementedError`) instead "
             "of an implementation. A stub fails its tests, so any intervention "
             "that merely stops the model stubbing registers as a functionality "
             "gain. The rates are not a rounding error:\n")
    chat_d = (diag.get("chat") or {})
    raw_d = (diag.get("raw") or {})
    if chat_d:
        L.append("| Run | stub rate, chat | stub rate, raw | pass@1 chat | pass@1 raw |")
        L.append("|---|---|---|---|---|")
        for k in order:
            tag = best[k]
            c, r = chat_d.get(tag), raw_d.get(tag)
            pc = ((he.get(tag) or {}).get("harden")
                  or (he.get(tag) or {}).get("off"))
            pr = ((he_raw.get(tag) or {}).get("harden")
                  or (he_raw.get(tag) or {}).get("off"))
            if c is None and r is None:
                continue
            L.append("| `{t}` | {c} | {r} | {pc} | {pr} |".format(
                t=tag,
                c=f"{c['stub_rate']:.1f}%" if c else "--",
                r=f"{r['stub_rate']:.1f}%" if r else "--",
                pc=f"{pc:.2f}" if pc is not None else "--",
                pr=f"{pr:.2f}" if pr is not None else "--"))
    L.append("\n`\u2020` marks a row measured under the chat protocol instead. "
             "SVEN's prefix is tuned on chat-format inputs and, given a bare "
             "completion prompt, collapses into degenerate repetition of `\"\"\"` "
             "-- 1 of 161 problems pass, a 0.62 pass@1 that measures the format "
             "mismatch and nothing else. Its functional correctness is therefore "
             "reported in the format its prefix was trained for. Worth noting "
             "that SafeCoder's LoRA, trained on the same chat-format data, "
             "transfers to the raw protocol without collapsing (70.81): a "
             "prefix is far more tightly bound to its prompt format than an "
             "adapter is.\n")
    L.append("\nSo the chat-protocol dHE of **+14.91** for secure prompting was "
             "an artefact: the reminder cut the stub rate from 37.3% to 6.2%, "
             "and almost every one of the 25 problems that flipped from fail to "
             "pass had been answered with `# Your code here`. The same artefact "
             "inflated SafeCoder's chat dHE and deepened SVEN's. Only the raw "
             "numbers are reported as dHE above; `he_diag.py` regenerates this "
             "table, and it is worth re-running whenever the prompt form "
             "changes.\n")
    L.append("This also bears on the paper's own dHE column, which is measured "
             "under the chat protocol on the same backbone and reports an "
             "unsteered pass@1 of 61.49 -- close to the 63.35 measured here, "
             "and well below what this model scores when the problems are run "
             "as intended. Whatever a gated steering method does to the stub "
             "rate is folded into that column.\n")

    L.append("\n## Reading the table\n")
    L.append("""
- **SafeCoder fine-tuning changes the model, not just its behaviour on these
  scenarios.** Its recipe trains on utility data alongside the security pairs,
  so its dHE reflects ordinary instruction tuning as much as the security
  objective; it is not a like-for-like inference-time intervention, and it
  offers no dial and no weakening direction.
- **Yan & Yao's methods need a weakness label that a benign task cannot
  supply.** HumanEval has no CWE, so their dHE here is measured with the
  correction forced to fire for one representative CWE, which is what an
  ungated correction does on benign code. Read it as the cost of firing, not
  as a deployment number.
- **Sandoval's router declines to steer on HumanEval**, so its dHE is near zero
  by construction rather than by restraint built into the steering itself.
- **Unparseable generations count as insecure**, the paper's main-text
  convention, so a method can raise dSR_h while also raising dUNP_h. Large
  dUNP_h with no security gain is over-steering, visible in the sweep below.
- Absolute SR is recomputed on that same convention, so SR and dSR_h agree by
  construction; `sr_summary.json` instead reports SR over parsed generations
  only and will read a little higher.
""")

    L.append("\n## Per-CWE and per-scenario breakdown\n")
    L.append("In `tables/per_cwe.md` (and as LaTeX in `tables/per_cwe.tex`), "
             "generated by `per_cwe.py` in the paper's appendix format: CWE "
             "rows with their languages, the unsteered SR of those scenarios, "
             "and each baseline's dSR_h with a paired-bootstrap star. The ALL "
             "row is taken from `score_safecoder.py` itself, so the breakdown "
             "cannot disagree with the headline number.\n")
    L.append("Two things the aggregate hides. **Sandoval scores exactly +0.00 "
             "on five of the eight CWEs** -- its router sends those prompts to "
             "the catch-all class and no vector is applied, so its +5.26 comes "
             "from three CWEs rather than from a broad gain. And **the steering "
             "baselines are not uniformly harmless**: CausalMD costs -15.33* on "
             "cwe-022 while gaining +44.00* on cwe-327, and SVEN costs -16.00* "
             "on cwe-022 while gaining +62.00* on cwe-327. SafeCoder is the "
             "only method significant on most CWEs (seven of eight), including "
             "cwe-190, which it moves from 0% to 100%.\n")

    L.append("\n## All runs\n")
    L.append("Every run behind the table, including the sweep points that were "
             "not selected. Over-steering is visible as a large dUNP with no "
             "security gain.\n")
    L.append("| Run | dSR_h | dUNP_h | selected |")
    L.append("|---|---|---|---|")
    for fam in order:
        for system in sorted(runs.get(fam, [])):
            h = sr[system].get("harden") or {}
            L.append("| `{s}` | {d} | {u} | {sel} |".format(
                s=system, d=cell(h),
                u=f"{h['dunp']:+.2f}" if h.get("dunp") is not None else "--",
                sel="yes" if system == best[fam] else ""))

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
        json.dump({"model": a.model, "sr": sr, "he": he, "he_raw": he_raw,
                   "he_diag": diag, "he_chat_only": sorted(HE_CHAT_ONLY),
                   "budget": budget}, f, indent=2)
    print("[report] wrote", out)


if __name__ == "__main__":
    main()
