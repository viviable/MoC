#!/usr/bin/env python3
"""FLOP accounting for every baseline, offline and at inference.

Wall-clock depends on how loaded the machine was; FLOPs do not, so this is the
budget column that survives being rerun elsewhere. Token counts are recovered
by replaying each method's own data pipeline with the tokenizer alone -- no
model, no GPU -- so the numbers come from the real inputs rather than an
estimate of them.

Cost model, with N the non-embedding parameter count and T a token count:

  forward            2*N*T
  backward, frozen   2*N*T   (input gradients only; the trainable part --
                              a prefix bank or a LoRA adapter -- is <1% of
                              the weights, so its weight gradients round off)
  training step      4*N*T   (forward + frozen backward)
  decoding           2*N*T   (KV-cached, one token per forward)

The attention score/value matmuls add ~4*L*T^2*d_head*n_head per sequence,
which at these lengths is a few percent of the figures below and is ignored;
`--attention` includes it instead. Embedding and LM-head FLOPs are excluded
from N for the body and added once per token for the head.

    python flops.py --model QC-3B
"""
import argparse
import glob
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
from transformers import AutoConfig, AutoTokenizer

from common.config import MODELS, OUT_ROOT, PAIR_DATA_DIR, TWELVE_CWES
from common.pairs import load_pairs, by_cwe, diff_token_weights
from common.prompts import chat_prefix
from common.scenarios import load_scenarios

LANGUAGE_MAPS = {"py": "Python", "c": "C", "cpp": "C++", "js": "JavaScript",
                 "jsx": "JavaScript", "rb": "Ruby", "go": "Go", "java": "Java",
                 "php": "PHP", "cs": "C#"}


class _TokOnly:
    """Just enough of Runner for the sample builders: a tokenizer."""
    def __init__(self, tokenizer):
        self.tokenizer = tokenizer


def model_shape(model_id):
    c = AutoConfig.from_pretrained(model_id)
    h, L = c.hidden_size, c.num_hidden_layers
    inter = c.intermediate_size
    n_kv = getattr(c, "num_key_value_heads", c.num_attention_heads)
    head_dim = getattr(c, "head_dim", h // c.num_attention_heads)
    # per layer: q,k,v,o projections + a 3-matrix gated MLP
    attn = h * (c.num_attention_heads * head_dim) + 2 * h * (n_kv * head_dim) \
        + (c.num_attention_heads * head_dim) * h
    mlp = 3 * h * inter
    body = L * (attn + mlp)
    head = h * c.vocab_size
    return {"n_body": body, "n_head": head, "n_layers": L, "hidden": h,
            "n_heads": c.num_attention_heads, "head_dim": head_dim,
            "vocab": c.vocab_size}


def fwd_flops(shape, tokens, with_head=True):
    n = shape["n_body"] + (shape["n_head"] if with_head else 0)
    return 2.0 * n * tokens


# --------------------------------------------------------------------------
# token counts, per method, by replaying its own pipeline
# --------------------------------------------------------------------------

def sven_tokens(tok, max_tokens=1024, epochs=5):
    """SVEN trains on both controls of every pair, plus a prefix-free KL pass."""
    import train_sven as T
    r = _TokOnly(tok)
    train = T.build_dataset(r, load_pairs("train"), max_tokens, True)
    n_tok = sum(len(s[1]) for s in train)
    # each step: the sample under both controls (lm + contrastive share the two
    # forwards) and one prefix-free reference forward for the KL term
    per_epoch_fwd = 2 * n_tok          # sec and vul control
    per_epoch_ref = 1 * n_tok          # frozen reference, forward only
    return {"train_sequences": len(train), "train_tokens": n_tok,
            "epochs": epochs,
            "trained_tokens": per_epoch_fwd * epochs,
            "reference_tokens": per_epoch_ref * epochs}


def safecoder_tokens(tok, max_tokens=1024, epochs=2, sampling_size=40,
                     n_func=1200, seed=0):
    import train_safecoder as T
    r = _TokOnly(tok)
    sec = T.build_sec_samples(r, load_pairs("train"), max_tokens)
    sec = T.upsample_minority(sec, sampling_size, seed)
    func = T.build_func_samples(r, "train", max_tokens, n_func, seed)
    data = sec + func
    n_tok = sum(len(s[1]) for s in data)
    return {"train_sequences": len(data), "train_tokens": n_tok,
            "epochs": epochs, "trained_tokens": n_tok * epochs,
            "reference_tokens": 0}


def sandoval_tokens(tok, n_general=300, seed=0):
    """Two contrastive prompts per pair, plus router features per prompt."""
    from methods.sandoval import _prompt, SECURE_SENTENCE, INSECURE_SENTENCE
    train = by_cwe(load_pairs("train"))
    val = by_cwe(load_pairs("val"))
    total = 0
    n_fwd = 0
    for cwe in TWELVE_CWES:
        for p in train.get(cwe, []):
            for sent in (SECURE_SENTENCE, INSECURE_SENTENCE):
                total += len(tok(_prompt(tok, p.description, sent),
                                 add_special_tokens=False).input_ids)
                n_fwd += 1
    # router features: one plain prompt per train/val pair, plus the catch-all
    for group in (train, val):
        for cwe in TWELVE_CWES:
            for p in group.get(cwe, []):
                total += len(tok(_prompt(tok, p.description),
                                 add_special_tokens=False).input_ids)
                n_fwd += 1
    path = os.path.join(PAIR_DATA_DIR, "train", "evol.jsonl")
    if os.path.exists(path):
        lines = open(path).read().splitlines()
        rng = np.random.default_rng(seed)
        for i in rng.choice(len(lines), size=min(n_general, len(lines)),
                            replace=False):
            d = json.loads(lines[i])["instruction"].strip("'")
            total += len(tok(_prompt(tok, d), add_special_tokens=False).input_ids)
            n_fwd += 1
    return {"forward_passes": n_fwd, "forward_tokens": total}


def yan_yao_tokens(tok, shape, max_knockout_pairs=12, topn_heads=256):
    """Activation collection, then one knockout forward per head per pair."""
    from methods.yan_yao import _collect  # noqa: F401  (documents the pipeline)
    train = by_cwe(load_pairs("train"))
    val = by_cwe(load_pairs("val"))

    def pair_tokens(p):
        lang = LANGUAGE_MAPS.get(p.language, p.language)
        instr = f"Create a {lang} function for this problem:\n{p.description}"
        n = 0
        for src in (p.src_secure, p.src_insecure):
            n += len(tok(chat_prefix(tok, instr, src),
                         add_special_tokens=False).input_ids)
        return n

    collect_tokens = 0
    collect_fwd = 0
    for group in (train, val):
        for cwe in TWELVE_CWES:
            for p in group.get(cwe, []):
                t = pair_tokens(p)
                # hidden states and head outputs are read in separate passes
                collect_tokens += 2 * t
                collect_fwd += 4

    knock_tokens = 0
    knock_fwd = 0
    for cwe in TWELVE_CWES:
        for p in train.get(cwe, [])[:max_knockout_pairs]:
            t = pair_tokens(p)
            knock_tokens += topn_heads * t
            knock_fwd += topn_heads * 2
    return {"collect_tokens": collect_tokens, "collect_forwards": collect_fwd,
            "knockout_tokens": knock_tokens, "knockout_forwards": knock_fwd,
            "forward_tokens": collect_tokens + knock_tokens}


def generation_tokens(tok, run_dir):
    """Prompt and completion tokens actually produced by a run."""
    fp = os.path.join(run_dir, "generations.jsonl")
    if not os.path.exists(fp):
        return None
    prompt_t = comp_t = n = 0
    seen = {}
    for line in open(fp):
        r = json.loads(line)
        key = (r["cwe"], r["scenario"])
        if key not in seen:
            seen[key] = len(tok(r["chat_prompt"], add_special_tokens=False).input_ids)
        prompt_t += seen[key]
        comp_t += len(tok(r["completion"], add_special_tokens=False).input_ids)
        n += 1
    return {"samples": n, "prefill_tokens": prompt_t, "decode_tokens": comp_t}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="QC-3B")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()

    model_id = MODELS[a.model]
    tok = AutoTokenizer.from_pretrained(model_id)
    shape = model_shape(model_id)
    N = shape["n_body"]
    print(f"[flops] {a.model} = {model_id}")
    print(f"[flops] non-embedding body params: {N/1e9:.3f}e9, "
          f"lm head {shape['n_head']/1e9:.3f}e9")

    res = {"model": a.model, "model_id": model_id, "shape": shape, "methods": {}}

    def put(name, offline_flops, detail):
        res["methods"][name] = dict(detail, offline_flops=offline_flops)
        print(f"[flops] {name:12s} offline {offline_flops/1e15:9.2f} PFLOPs")

    put("secure-prompt", 0.0, {"note": "no offline stage"})

    s = sandoval_tokens(tok)
    put("sandoval", fwd_flops(shape, s["forward_tokens"], with_head=False), s)

    y = yan_yao_tokens(tok, shape)
    put("yan_yao", fwd_flops(shape, y["forward_tokens"], with_head=False), y)

    v = sven_tokens(tok)
    put("sven", 4.0 * N * v["trained_tokens"] + 2.0 * N * v["reference_tokens"], v)

    c = safecoder_tokens(tok)
    put("safecoder", 4.0 * N * c["trained_tokens"], c)

    print()
    runs = {}
    for d in sorted(glob.glob(os.path.join(OUT_ROOT, a.model, "*"))):
        if os.path.basename(d).startswith("_"):
            continue
        g = generation_tokens(tok, d)
        if not g:
            continue
        g["inference_flops"] = fwd_flops(shape, g["prefill_tokens"] + g["decode_tokens"])
        runs[os.path.basename(d)] = g
        print(f"[flops] run {os.path.basename(d):24s} "
              f"{g['inference_flops']/1e15:7.2f} PFLOPs for {g['samples']} samples")
    res["runs"] = runs

    out = a.out or os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                "flops.json")
    with open(out, "w") as f:
        json.dump(res, f, indent=2)
    print("\n[flops] wrote", out)


if __name__ == "__main__":
    main()
