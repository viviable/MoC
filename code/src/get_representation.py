"""Extract per-layer hidden states for SVEN paired data.

For each (secure, vulnerable) pair of a CWE, run the LLM on both versions with
the few-shot + CWE-description prompt, mean-pool the hidden states over the
token span covering the modified lines, and save the result at *every*
transformer block. Falls back to the last token if the span can't be located.
The span itself is also saved so the dynamic NN-based correction can still use
per-token supervision later.

Output layout (one file per CWE per split):
    {save_path}/{cwe}_{split}.pt
        {
            "cwe": "cwe-022",
            "hidden_states": tensor [N, 2, L+1, d]   # N pairs, [0]=secure, [1]=vul
            "vul_token_span": tensor [N, 2, 2]       # (m, n) per sample
            "indices": list[int]                     # original record indices
        }
"""
import argparse
import os
import random
from typing import List

import torch
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer

from utils import CWES, build_prompt, load_split, sample_few_shot, find_change_token_span


def load_model(model_name: str, dtype=torch.bfloat16):
    tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        torch_dtype=dtype,
        device_map="auto",
        trust_remote_code=True,
    )
    model.eval()
    return model, tokenizer


@torch.no_grad()
def forward_hidden_states(model, tokenizer, text: str, max_len: int, device,
                          span=None, last_k=0):
    enc = tokenizer(
        text,
        return_tensors="pt",
        truncation=True,
        max_length=max_len,
        add_special_tokens=True,
    ).to(device)
    out = model(**enc, output_hidden_states=True, use_cache=False)
    T = enc.input_ids.size(1)
    if last_k > 0:
        # mean over the last `last_k` token positions (the decision region)
        m, n = max(0, T - last_k), T
    elif span is None:
        m, n = T - 1, T
    else:
        m, n = span
        m = max(0, min(int(m), T - 1))
        n = max(m + 1, min(int(n), T))
    # tuple length L+1, each [1, T, d]; mean-pool over [m:n]
    pooled = torch.stack(
        [h[0, m:n, :].mean(dim=0).detach().cpu().float() for h in out.hidden_states],
        dim=0,
    )
    del out
    torch.cuda.empty_cache()
    return pooled, (m, n)  # [L+1, d], (m, n)


def process_cwe(args, model, tokenizer, cwe: str, split: str, device):
    records = load_split(args.data_root, split, cwe)
    if args.max_examples > 0:
        records = records[: args.max_examples]
    # Few-shot pool comes from TRAIN split, regardless of which split we encode.
    if args.few_shot_pairs > 0:
        fewshot_pool = load_split(args.data_root, "train", cwe)
    else:
        fewshot_pool = None

    hidden_secure, hidden_vul = [], []
    span_secure, span_vul = [], []
    kept_idx = []

    for i, rec in enumerate(tqdm(records, desc=f"{cwe}/{split}")):
        few_shot = (
            sample_few_shot(fewshot_pool, args.few_shot_pairs, seed=args.seed + i,
                            exclude_idx=i if split == "train" else -1)
            if fewshot_pool is not None else None
        )
        for code_field, store_h, store_span in (
            ("func_src_after", hidden_secure, span_secure),
            ("func_src_before", hidden_vul, span_vul),
        ):
            code = rec[code_field]
            text = build_prompt(code, cwe, few_shot)
            lk = 0
            if args.pool == "last_token":
                # Paper §3.1: hidden state at the last-token (decision) position of
                # the detection prompt. Passing span=None makes forward_hidden_states
                # take (T-1, T) i.e. the final token.
                span = None
            elif args.pool == "lastk_mean":
                # Mean over the last `--last_k` token positions (decision region).
                span = None
                lk = args.last_k
            elif args.pool == "code_mean":
                # Mean over the whole test-code region (broader than the changed span).
                cstart = text.find(code)
                enc = tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)
                offs = enc["offset_mapping"]
                m = next((k for k, (a, b) in enumerate(offs) if b > cstart), 0)
                n = next((k for k, (a, b) in enumerate(offs) if a >= cstart + len(code)), len(offs))
                span = (m, max(m + 1, n))
            else:  # span_mean (original: mean over the changed-line span)
                span = find_change_token_span(tokenizer, text, code, rec.get("line_changes", {}))
            try:
                h, used_span = forward_hidden_states(
                    model, tokenizer, text, args.max_len, device, span=span, last_k=lk,
                )
            except RuntimeError as e:
                print(f"OOM/error on {cwe} idx {i} field {code_field}: {e}")
                torch.cuda.empty_cache()
                continue
            store_h.append(h)
            store_span.append(torch.tensor(list(used_span), dtype=torch.long))
        if len(hidden_secure) == len(hidden_vul) and len(hidden_secure) > len(kept_idx):
            kept_idx.append(i)

    if not hidden_secure:
        print(f"[{cwe}/{split}] no samples encoded, skipping save")
        return

    # [N, 2, L+1, d]
    hs = torch.stack([torch.stack([s, v], dim=0)
                      for s, v in zip(hidden_secure, hidden_vul)], dim=0)
    sp = torch.stack([torch.stack([s, v], dim=0)
                      for s, v in zip(span_secure, span_vul)], dim=0)
    out = {"cwe": cwe, "hidden_states": hs, "vul_token_span": sp, "indices": kept_idx}
    os.makedirs(args.save_path, exist_ok=True)
    out_fp = os.path.join(args.save_path, f"{cwe}_{split}.pt")
    torch.save(out, out_fp)
    print(f"[{cwe}/{split}] saved {hs.shape} -> {out_fp}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model_name", required=True,
                   help="HF id or local path, e.g. Qwen/Qwen2.5-Coder-7B")
    p.add_argument("--data_root", default="../data/sven")
    p.add_argument("--save_path", required=True)
    p.add_argument("--splits", nargs="+", default=["train", "val"])
    p.add_argument("--cwes", nargs="+", default=CWES)
    p.add_argument("--few_shot_pairs", type=int, default=2,
                   help="Number of paired (vul,secure) records to include as few-shot examples.")
    p.add_argument("--max_examples", type=int, default=0, help="0=all")
    p.add_argument("--max_len", type=int, default=4096)
    p.add_argument("--pool", choices=["span_mean", "last_token", "lastk_mean", "code_mean"],
                   default="span_mean",
                   help="Token pooling for the probe representation. span_mean=orig "
                        "(mean over changed lines); last_token=decision-position hidden "
                        "state; lastk_mean=mean over the last --last_k tokens; "
                        "code_mean=mean over the whole test-code region.")
    p.add_argument("--last_k", type=int, default=5,
                   help="Number of final tokens to mean-pool when --pool=lastk_mean.")
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, tokenizer = load_model(args.model_name)

    for split in args.splits:
        for cwe in args.cwes:
            process_cwe(args, model, tokenizer, cwe, split, device)


if __name__ == "__main__":
    main()
