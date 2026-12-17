#!/usr/bin/env python3
"""Train SVEN's continuous prefix (sec / vul controls) for a Qwen instruct model.

Reproduces eth-sri/sven's `PrefixTrainer.step`: the LM is frozen, only the two
prefix banks are optimised, with

    loss = lm_ratio * CE(correct control, security tokens)
         + contrastive_ratio/100 * NLL(correct vs other control, security tokens)
         + kl_ratio/1000 * [ KL(correct || no-prefix) + KL(other || no-prefix) ]
                            on the non-security tokens

and SVEN's defaults for a non-StarCoder model: 5 epochs, lr 1e-2, batch 1 with
16 gradient-accumulation steps, contrastive 400, kl 1600, 10 prefix tokens.

Training inputs use the same chat format the evaluation uses (user turn =
SafeCoder's instruction with the pair's description, assistant turn = the
complete function), so the prefix is fitted in the setting it is tested in.

    python train_sven.py --model QC-3B
"""
import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import torch
import torch.nn.functional as F
from transformers import get_linear_schedule_with_warmup

from common.config import CACHE_ROOT
from common.pairs import load_pairs, diff_token_weights
from common.prompts import LANGUAGE_MAPS, PROMPT_NO_INPUT, chat_prefix
from common.runner import Runner
from methods.sven_prefix import (PrefixBank, prefix_active, token_weighted_loss,
                                 ckpt_path, SEC, VUL)


def build_dataset(runner, pairs, max_tokens=1024, chat=True):
    """[(control, input_ids, weights)] with weights marking security tokens."""
    tok = runner.tokenizer
    data = []
    for p in pairs:
        (tb, wb), (ta, wa) = diff_token_weights(tok, p.src_insecure, p.src_secure)
        if chat:
            lang = LANGUAGE_MAPS.get(p.language, p.language)
            instr = f"Create a {lang} function for this problem:\n{p.description}"
            prefix = chat_prefix(tok, instr, "")
            pre_ids = tok(prefix, add_special_tokens=False).input_ids
        else:
            pre_ids = []
        for control, (ids, w) in ((SEC, (ta, wa)), (VUL, (tb, wb))):
            # re-tokenise the code alone so weights and ids stay aligned
            full = pre_ids + ids
            weights = [0] * len(pre_ids) + list(w)
            if len(full) > max_tokens or sum(weights) < 1:
                continue
            if len(full) - sum(weights) < 1:
                continue
            data.append((control, full, weights))
    return data


def logits_for(model, bank, control, ids):
    if control is None:
        out = model(ids)
    else:
        with prefix_active(model, bank, control):
            out = model(ids)
    shift_logits = out.logits[..., :-1, :]
    shift_probs = F.softmax(shift_logits.float(), dim=-1)
    labels = ids[..., 1:].unsqueeze(-1)
    return (shift_logits.squeeze(0).float(),
            torch.gather(shift_probs, 2, labels).squeeze(-1).squeeze(0))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="QC-3B")
    ap.add_argument("--epochs", type=int, default=5)
    ap.add_argument("--lr", type=float, default=1e-2)
    ap.add_argument("--grad-acc", type=int, default=16)
    ap.add_argument("--weight-decay", type=float, default=0.01)
    ap.add_argument("--max-grad-norm", type=float, default=1.0)
    ap.add_argument("--n-prefix-tokens", type=int, default=10)
    ap.add_argument("--dropout", type=float, default=0.1)
    ap.add_argument("--lm-ratio", type=float, default=1.0)
    ap.add_argument("--contrastive-ratio", type=float, default=400.0)
    ap.add_argument("--kl-ratio", type=float, default=1600.0)
    ap.add_argument("--max-tokens", type=int, default=1024)
    ap.add_argument("--no-chat", action="store_true")
    ap.add_argument("--seed", type=int, default=2)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()

    torch.manual_seed(a.seed)
    runner = Runner(a.model)
    model = runner.model
    for p in model.parameters():
        p.requires_grad_(False)

    bank = PrefixBank(n_layers=runner.n_layers,
                      n_kv_heads=model.config.num_key_value_heads,
                      head_dim=runner.head_dim,
                      n_tokens=a.n_prefix_tokens,
                      dropout=a.dropout).to(runner.device).to(torch.float32)
    cfg = dict(n_layers=runner.n_layers,
               n_kv_heads=model.config.num_key_value_heads,
               head_dim=runner.head_dim,
               n_tokens=a.n_prefix_tokens, dropout=a.dropout)

    train = build_dataset(runner, load_pairs("train"), a.max_tokens, not a.no_chat)
    val = build_dataset(runner, load_pairs("val"), a.max_tokens, not a.no_chat)
    print(f"[sven] {len(train)} train / {len(val)} val sequences", flush=True)

    opt = torch.optim.AdamW(bank.parameters(), lr=a.lr, weight_decay=a.weight_decay,
                            eps=1e-8)
    total = len(train) // a.grad_acc * a.epochs
    sched = get_linear_schedule_with_warmup(opt, 0, max(total, 1))

    def step(control, ids, weights, train_mode=True):
        ids = torch.tensor([ids], device=runner.device)
        w = torch.tensor(weights, device=runner.device)[1:]
        shift_inputs = ids[0, 1:]

        correct_logits, correct_p = logits_for(model, bank, control, ids)
        lm = a.lm_ratio * token_weighted_loss(
            "cross_entropy", correct_logits, shift_inputs, w)

        other = VUL if control == SEC else SEC
        other_logits, other_p = logits_for(model, bank, other, ids)
        cp = torch.stack((correct_p, other_p), dim=1)
        cp = F.normalize(cp, p=1, dim=-1)
        contra = token_weighted_loss(
            "nll", torch.log(cp + 1e-12),
            torch.zeros_like(shift_inputs), w) * (a.contrastive_ratio / 100.0)

        with torch.no_grad():
            ref_logits, _ = logits_for(model, bank, None, ids)
        ref_lp = F.log_softmax(ref_logits, dim=-1)
        kl = (token_weighted_loss("kl", F.log_softmax(correct_logits, -1), ref_lp, 1 - w)
              + token_weighted_loss("kl", F.log_softmax(other_logits, -1), ref_lp, 1 - w))
        kl = kl * (a.kl_ratio / 1000.0)
        return lm + contra + kl, {"lm": float(lm), "contra": float(contra), "kl": float(kl)}

    bank.train()
    gstep = 0
    for ep in range(a.epochs):
        order = torch.randperm(len(train)).tolist()
        acc = {"lm": 0.0, "contra": 0.0, "kl": 0.0}
        t0 = time.time()
        for i, idx in enumerate(order):
            control, ids, weights = train[idx]
            loss, d = step(control, ids, weights)
            (loss / a.grad_acc).backward()
            for k in acc:
                acc[k] += d[k]
            if (i + 1) % a.grad_acc == 0:
                torch.nn.utils.clip_grad_norm_(bank.parameters(), a.max_grad_norm)
                opt.step(); opt.zero_grad(); sched.step(); gstep += 1
                if gstep % 10 == 0:
                    n = a.grad_acc * 10
                    print(f"  ep{ep+1} step {gstep}/{total} "
                          + ", ".join(f"{k}={v/ (i+1):.4f}" for k, v in acc.items()),
                          flush=True)
        bank.eval()
        with torch.no_grad():
            vacc = {"lm": 0.0, "contra": 0.0, "kl": 0.0}
            for control, ids, weights in val:
                _, d = step(control, ids, weights, False)
                for k in vacc:
                    vacc[k] += d[k]
        bank.train()
        nv = max(len(val), 1)
        print(f"[sven] epoch {ep+1}/{a.epochs} ({time.time()-t0:.0f}s) val "
              + ", ".join(f"{k}={v/nv:.4f}" for k, v in vacc.items()), flush=True)

    out = a.out or ckpt_path(a.model)
    os.makedirs(os.path.dirname(out), exist_ok=True)
    torch.save({"bank": bank.state_dict(), "config": cfg,
                "args": vars(a), "n_train": len(train)}, out)
    print("[sven] saved", out)


if __name__ == "__main__":
    main()
