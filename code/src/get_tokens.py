"""Cache per-token hidden states over the code region, for logit aggregation.

Pooling hidden states and then probing (`code_max`) is NOT the same as probing
every token and then aggregating the logits: max over hidden units mixes
features from different tokens into a vector that no token actually produced,
whereas max over per-token logits asks "is there ANY token that looks
vulnerable" -- the natural form for a localised flaw like a bad array index.

Tokens are sampled uniformly across the code block (capped at --max_tok) so
long functions stay affordable and short ones are kept whole.
"""
import argparse, os, random
import torch
from tqdm import tqdm

from utils import CWES, build_prompt, load_split, sample_few_shot
from utils_span import code_token_range
from get_representation import load_model


@torch.no_grad()
def tokens_for(model, tokenizer, text, code, max_len, max_tok, layers, device):
    enc = tokenizer(text, return_tensors="pt", truncation=True, max_length=max_len,
                    add_special_tokens=True, return_offsets_mapping=True)
    offsets = enc.pop("offset_mapping")[0].tolist()
    enc = {k: v.to(device) for k, v in enc.items()}
    T = enc["input_ids"].size(1)
    out = model(**enc, output_hidden_states=True, use_cache=False)
    hs = out.hidden_states
    cm, cn = code_token_range(offsets, text, code, T)
    idx = torch.linspace(cm, cn - 1, steps=min(max_tok, cn - cm)).long()
    got = torch.stack([hs[l][0, idx, :].float().half().cpu() for l in layers], 0)
    del out, hs
    torch.cuda.empty_cache()
    return got, len(idx)          # [n_layers, k, d], k


def process(args, model, tokenizer, cwe, split, device, layers):
    fp = os.path.join(args.save_path, f"{cwe}_{split}.pt")
    if args.skip_existing and os.path.exists(fp):
        print(f"[{cwe}/{split}] cached, skipping"); return
    recs = load_split(args.data_root, split, cwe)
    pool = load_split(args.data_root, "train", cwe) if args.few_shot_pairs > 0 else None
    H, K = [], []
    for i, rec in enumerate(tqdm(recs, desc=f"{cwe}/{split}")):
        fs = (sample_few_shot(pool, args.few_shot_pairs, seed=args.seed + i,
                              exclude_idx=i if split == "train" else -1)
              if pool is not None else None)
        per, ks = [], []
        for field in ("func_src_after", "func_src_before"):
            code = rec[field]
            t, k = tokens_for(model, tokenizer, build_prompt(code, cwe, fs), code,
                              args.max_len, args.max_tok, layers, device)
            pad = args.max_tok - t.shape[1]
            if pad > 0:
                t = torch.cat([t, torch.zeros(t.shape[0], pad, t.shape[2],
                                              dtype=t.dtype)], dim=1)
            per.append(t); ks.append(k)
        H.append(torch.stack(per, 0)); K.append(ks)
    if len(H) < 0.8 * len(recs):
        raise RuntimeError(f"[{cwe}/{split}] only {len(H)}/{len(recs)} encoded")
    os.makedirs(args.save_path, exist_ok=True)
    torch.save({"cwe": cwe, "layers": layers, "hidden": torch.stack(H, 0),
                "n_tok": torch.tensor(K)}, fp)
    print(f"[{cwe}/{split}] {tuple(torch.stack(H,0).shape)} -> {fp}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model_name", required=True)
    p.add_argument("--data_root", default="data/sven")
    p.add_argument("--save_path", required=True)
    p.add_argument("--splits", nargs="+", default=["train", "val"])
    p.add_argument("--cwes", nargs="+", default=CWES)
    p.add_argument("--few_shot_pairs", type=int, default=2)
    p.add_argument("--max_len", type=int, default=4096)
    p.add_argument("--max_tok", type=int, default=64)
    p.add_argument("--layer_stride", type=int, default=8)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--skip_existing", type=int, default=1)
    args = p.parse_args()
    random.seed(args.seed); torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, tokenizer = load_model(args.model_name)
    nl = model.config.text_config.num_hidden_layers if hasattr(model.config, "text_config") \
        else model.config.num_hidden_layers
    layers = list(range(0, nl + 1, args.layer_stride))
    print(f"[info] caching layers {layers}, up to {args.max_tok} tokens/example")
    for split in args.splits:
        for cwe in args.cwes:
            process(args, model, tokenizer, cwe, split, device, layers)


if __name__ == "__main__":
    main()
