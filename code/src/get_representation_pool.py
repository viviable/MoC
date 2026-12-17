"""Cache SIX readouts per (example, layer) in a single forward pass.

    0 last          last token of the whole prompt          diff-free
    1 code_mean     mean over the code block                diff-free
    2 code_max      elementwise max over the code block     diff-free
    3 span_mean     mean over the CORRECT per-version span  diff-aware
    4 span_max      max over that span                      diff-aware
    5 span_old      mean over the pipeline's buggy span     diff-aware (ablation)

The diff-free readouts cannot be contaminated by span-extraction defects, so
they are the honest test of whether the vulnerability is linearly decodable.
The diff-aware ones may be stronger but inherit whatever the diff says; the
`span_valid` flag records whether that side genuinely had a changed region.

Output: {save_path}/{cwe}_{split}.pt
    hidden_states [N, 2, 6, L+1, d] float16   ([:,0]=secure, [:,1]=vulnerable)
    span_valid    [N, 2] bool
    span_len      [N, 2, 2] long   (corrected span len, legacy span len)
"""
import argparse, os, random
import torch
from tqdm import tqdm

from utils import CWES, build_prompt, load_split, sample_few_shot
from utils_span import span_token_range, code_token_range, legacy_span
from get_representation import load_model

READOUTS = ["last", "code_mean", "code_max", "span_mean", "span_max", "span_old"]


@torch.no_grad()
def readouts_for(model, tokenizer, text, code, line_changes, side, max_len, device):
    enc = tokenizer(text, return_tensors="pt", truncation=True, max_length=max_len,
                    add_special_tokens=True, return_offsets_mapping=True)
    offsets = enc.pop("offset_mapping")[0].tolist()
    enc = {k: v.to(device) for k, v in enc.items()}
    T = enc["input_ids"].size(1)
    out = model(**enc, output_hidden_states=True, use_cache=False)
    hs = out.hidden_states

    (cm, cn) = code_token_range(offsets, text, code, T)
    (sm, sn), valid = span_token_range(offsets, text, code, line_changes, side, T)
    lm, ln = legacy_span(tokenizer, text, code, line_changes)
    lm, ln = max(0, min(lm, T - 1)), max(1, min(ln, T))
    if ln <= lm:
        ln = min(T, lm + 1)

    # One layer at a time: keep only [6, d] per layer on GPU, never the whole
    # [L+1, T, d] stack in fp32 (that is ~2.2 GB per forward at T=4096, d=4096).
    per_layer = []
    for h in hs:
        v = h[0].float()                               # [T, d]
        per_layer.append(torch.stack([
            v[-1, :],
            v[cm:cn, :].mean(dim=0),
            v[cm:cn, :].max(dim=0).values,
            v[sm:sn, :].mean(dim=0),
            v[sm:sn, :].max(dim=0).values,
            v[lm:ln, :].mean(dim=0),
        ], dim=0).half().cpu())                        # [6, d]
        del v
    del out, hs
    r = torch.stack(per_layer, dim=1)                  # [6, L+1, d]
    torch.cuda.empty_cache()
    return r, valid, (sn - sm, ln - lm)


def process(args, model, tokenizer, cwe, split, device):
    out_fp = os.path.join(args.save_path, f"{cwe}_{split}.pt")
    if args.skip_existing and os.path.exists(out_fp):
        print(f"[{cwe}/{split}] already cached, skipping")
        return
    records = load_split(args.data_root, split, cwe)
    pool = load_split(args.data_root, "train", cwe) if args.few_shot_pairs > 0 else None
    H, V, S = [], [], []
    n_oom = n_err = 0
    for i, rec in enumerate(tqdm(records, desc=f"{cwe}/{split}")):
        fs = (sample_few_shot(pool, args.few_shot_pairs, seed=args.seed + i,
                              exclude_idx=i if split == "train" else -1)
              if pool is not None else None)
        per, val, ln = [], [], []
        for field, side in (("func_src_after", "secure"), ("func_src_before", "vulnerable")):
            code = rec[field]
            text = build_prompt(code, cwe, fs)
            try:
                r, ok, l = readouts_for(model, tokenizer, text, code,
                                        rec.get("line_changes", {}), side,
                                        args.max_len, device)
            except torch.cuda.OutOfMemoryError as e:
                n_oom += 1
                print(f"  OOM {cwe}/{split}[{i}]/{side}: {str(e)[:120]}")
                torch.cuda.empty_cache(); per = []; break
            except RuntimeError as e:
                n_err += 1
                print(f"  skip {cwe}/{split}[{i}]/{side}: {str(e)[:120]}")
                torch.cuda.empty_cache(); per = []; break
            per.append(r); val.append(ok); ln.append(l)
        if len(per) != 2:
            continue
        H.append(torch.stack(per, 0)); V.append(val); S.append(ln)
    if not H or len(H) < 0.8 * len(records):
        raise RuntimeError(
            f"[{cwe}/{split}] encoded only {len(H)}/{len(records)} records "
            f"({n_oom} OOM, {n_err} other). Refusing to write a partial cache "
            f"or let the caller mistake this for success.")
    blob = {"cwe": cwe, "readouts": READOUTS,
            "hidden_states": torch.stack(H, 0),
            "span_valid": torch.tensor(V, dtype=torch.bool),
            "span_len": torch.tensor(S, dtype=torch.long)}
    os.makedirs(args.save_path, exist_ok=True)
    fp = os.path.join(args.save_path, f"{cwe}_{split}.pt")
    torch.save(blob, fp)
    print(f"[{cwe}/{split}] {tuple(blob['hidden_states'].shape)} "
          f"span_valid={blob['span_valid'].float().mean():.2f} -> {fp}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model_name", required=True)
    p.add_argument("--data_root", default="data/sven")
    p.add_argument("--save_path", required=True)
    p.add_argument("--splits", nargs="+", default=["train", "val"])
    p.add_argument("--cwes", nargs="+", default=CWES)
    p.add_argument("--few_shot_pairs", type=int, default=2)
    p.add_argument("--max_len", type=int, default=4096)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--skip_existing", type=int, default=1,
                   help="Skip CWEs whose output file already exists, so an "
                        "interrupted run resumes instead of redoing everything.")
    args = p.parse_args()
    random.seed(args.seed); torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, tokenizer = load_model(args.model_name)
    for split in args.splits:
        for cwe in args.cwes:
            process(args, model, tokenizer, cwe, split, device)


if __name__ == "__main__":
    main()
