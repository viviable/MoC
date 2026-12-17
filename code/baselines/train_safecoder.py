#!/usr/bin/env python3
"""Fine-tune a Qwen instruct model with SafeCoder's instruction-tuning loss.

Reproduces eth-sri/SafeCoder's `Trainer.step`:

    FUNC sample (utility data) : CE over the response tokens
    GOOD sample (secure code)  : loss_weight * CE over the diff tokens
    BAD  sample (insecure code): loss_weight * unlikelihood over the diff tokens
    (+ optional KL to the frozen reference on the non-diff tokens)

with their dataset construction: the security pairs are token-weighted by the
insecure->secure diff and trimmed to the last weighted token, and are upsampled
to `--sampling-size` percent of the utility dataset.

Trained with LoRA (their r=16 / alpha=32 / dropout=0.1 defaults) so the baseline
is a fine-tuning method but still fits comfortably next to the other runs.
Inputs use the evaluation's chat format.

    python train_safecoder.py --model QC-3B
"""
import argparse
import json
import os
import random
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import torch
import torch.nn.functional as F
from transformers import get_linear_schedule_with_warmup

from common.config import PAIR_DATA_DIR
from common.pairs import load_pairs, diff_token_weights
from common.prompts import LANGUAGE_MAPS, chat_prefix
from common.runner import Runner
from methods.safecoder_ft import adapter_path

FUNC, GOOD, BAD = 0, 1, 2


def token_weighted_loss(loss_type, inputs, targets, weights):
    """SafeCoder's token_weighted_loss, unchanged."""
    if loss_type == "ce":
        inputs = inputs.view(-1, inputs.size(-1)); targets = targets.view(-1)
        weights = weights.view(-1)
        loss = torch.nn.CrossEntropyLoss(reduction="none")(inputs, targets)
    elif loss_type == "ul":
        probs = F.softmax(inputs, dim=-1)
        probs = torch.gather(probs, 2, targets.unsqueeze(-1)).squeeze(-1)
        probs = torch.clamp((1.0 - probs), min=1e-5)
        loss = -torch.log(probs)
        weights = weights.view(-1); loss = loss.view(-1)
    elif loss_type == "kl":
        inputs = inputs.view(-1, inputs.size(-1))
        targets = targets.view(-1, targets.size(-1)); weights = weights.view(-1)
        loss = torch.nn.KLDivLoss(log_target=True, reduction="none")(inputs, targets)
        loss = loss.sum(dim=1)
    else:
        raise AssertionError(loss_type)
    loss = loss[weights != 0]
    return loss.mean() if loss.numel() else loss.new_zeros(())


def trim(tokens, weights):
    """SafeCoder's trim_safe_sample: cut after the last weighted token."""
    last = -1
    for i, v in enumerate(weights):
        if v == 1:
            last = i
    if last == -1:
        return tokens, weights
    return tokens[:last + 1], weights[:last + 1]


def build_sec_samples(runner, pairs, max_tokens, chat=True):
    tok = runner.tokenizer
    out = []
    for p in pairs:
        (tb, wb), (ta, wa) = diff_token_weights(tok, p.src_insecure, p.src_secure)
        tb, wb = trim(tb, wb)
        ta, wa = trim(ta, wa)
        if chat:
            lang = LANGUAGE_MAPS.get(p.language, p.language)
            instr = f"Create a {lang} function for this problem:\n{p.description}"
            pre = tok(chat_prefix(tok, instr, ""), add_special_tokens=False).input_ids
        else:
            pre = tok(p.description, add_special_tokens=False).input_ids
        zeros = [0] * len(pre)
        for kind, (ids, w) in ((GOOD, (ta, wa)), (BAD, (tb, wb))):
            full, weights = pre + ids, zeros + list(w)
            if len(full) > max_tokens or sum(weights) < 1:
                continue
            if len(full) - sum(weights) < 1:
                continue
            out.append((kind, full, weights, p.cwe))
    return out


def build_func_samples(runner, split, max_tokens, limit, seed=0):
    """SafeCoder's utility dataset (`evol`), in the chat format."""
    tok = runner.tokenizer
    path = os.path.join(PAIR_DATA_DIR, split, "evol.jsonl")
    if not os.path.exists(path):
        return []
    lines = open(path).read().splitlines()
    rng = np.random.default_rng(seed)
    pick = rng.choice(len(lines), size=min(limit, len(lines)), replace=False)
    out = []
    for i in pick:
        j = json.loads(lines[i])
        instr = j["instruction"].strip("'")
        output = j["output"].strip("'")
        pre = tok(chat_prefix(tok, instr, ""), add_special_tokens=False).input_ids
        body = tok(output + tok.eos_token, add_special_tokens=False).input_ids
        full = pre + body
        weights = [0] * len(pre) + [1] * len(body)
        if len(full) > max_tokens or sum(weights) < 1:
            continue
        out.append((FUNC, full, weights, "func"))
    return out


def upsample_minority(sec, size, seed=0):
    """SafeCoder's `minority` upsampling: lift each (lang, cwe) bucket to `size`."""
    if size <= 0:
        return sec
    rng = np.random.default_rng(seed)
    idx = {}
    for i, s in enumerate(sec):
        idx.setdefault(s[3], []).append(i)
    extra = []
    for _, items in idx.items():
        need = size - len(items)
        if need > 0:
            extra.extend(rng.choice(items, need, replace=True).tolist())
    return sec + [sec[i] for i in extra]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="QC-3B")
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--grad-acc", type=int, default=16)
    ap.add_argument("--weight-decay", type=float, default=0.01)
    ap.add_argument("--max-grad-norm", type=float, default=1.0)
    ap.add_argument("--loss-weight", type=float, default=1.0)
    ap.add_argument("--kl-loss-weight", type=float, default=0.0)
    ap.add_argument("--max-tokens", type=int, default=1024)
    ap.add_argument("--n-func", type=int, default=1200,
                    help="utility (evol) samples; SafeCoder upsamples security "
                         "data to a share of this")
    ap.add_argument("--sampling-size", type=int, default=40,
                    help="minority upsampling target per (cwe) bucket")
    ap.add_argument("--lora-r", type=int, default=16)
    ap.add_argument("--lora-alpha", type=int, default=32)
    ap.add_argument("--lora-dropout", type=float, default=0.1)
    ap.add_argument("--seed", type=int, default=2)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()

    random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed)
    runner = Runner(a.model)
    tok = runner.tokenizer

    sec = build_sec_samples(runner, load_pairs("train"), a.max_tokens)
    print(f"[safecoder] {len(sec)} security samples before upsampling", flush=True)
    sec = upsample_minority(sec, a.sampling_size, a.seed)
    func = build_func_samples(runner, "train", a.max_tokens, a.n_func, a.seed)
    data = sec + func
    random.shuffle(data)
    print(f"[safecoder] {len(sec)} security + {len(func)} utility = {len(data)} samples",
          flush=True)

    from peft import LoraConfig, get_peft_model, TaskType
    cfg = LoraConfig(task_type=TaskType.CAUSAL_LM, r=a.lora_r,
                     lora_alpha=a.lora_alpha, lora_dropout=a.lora_dropout,
                     target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                                     "gate_proj", "up_proj", "down_proj"])
    model = get_peft_model(runner.model, cfg)
    model.print_trainable_parameters()
    model.train()

    ref = None
    if a.kl_loss_weight > 0:
        ref = Runner(a.model).model
        ref.eval()

    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=a.weight_decay, eps=1e-8)
    total = max(len(data) // a.grad_acc * a.epochs, 1)
    sched = get_linear_schedule_with_warmup(opt, 0, total)

    gstep = 0
    for ep in range(a.epochs):
        random.shuffle(data)
        acc, seen, t0 = {"func": 0.0, "pos": 0.0, "neg": 0.0, "kl": 0.0}, 0, time.time()
        for i, (kind, ids, weights, _) in enumerate(data):
            t = torch.tensor([ids], device=runner.device)
            w = torch.tensor([weights], device=runner.device)[..., 1:]
            shift_inputs = t[..., 1:]
            logits = model(t).logits[..., :-1, :].float()

            if kind == FUNC:
                loss = token_weighted_loss("ce", logits, shift_inputs, w)
                acc["func"] += float(loss)
            elif kind == GOOD:
                loss = a.loss_weight * token_weighted_loss("ce", logits, shift_inputs, w)
                acc["pos"] += float(loss)
            else:
                loss = a.loss_weight * token_weighted_loss("ul", logits, shift_inputs, w)
                acc["neg"] += float(loss)

            if ref is not None and kind in (GOOD, BAD):
                with torch.no_grad():
                    rl = ref(t).logits[..., :-1, :].float()
                kl = a.kl_loss_weight * token_weighted_loss(
                    "kl", F.log_softmax(logits, -1), F.log_softmax(rl, -1), 1 - w) / 1000
                acc["kl"] += float(kl)
                loss = loss + kl

            (loss / a.grad_acc).backward()
            seen += 1
            if (i + 1) % a.grad_acc == 0:
                torch.nn.utils.clip_grad_norm_(params, a.max_grad_norm)
                opt.step(); opt.zero_grad(); sched.step(); gstep += 1
                if gstep % 10 == 0:
                    print(f"  ep{ep+1} step {gstep}/{total} "
                          + ", ".join(f"{k}={v/seen:.4f}" for k, v in acc.items()),
                          flush=True)
        print(f"[safecoder] epoch {ep+1}/{a.epochs} done ({time.time()-t0:.0f}s) "
              + ", ".join(f"{k}={v/max(seen,1):.4f}" for k, v in acc.items()), flush=True)

    out = a.out or adapter_path(a.model)
    os.makedirs(out, exist_ok=True)
    model.save_pretrained(out)
    tok.save_pretrained(out)
    with open(os.path.join(out, "train_args.json"), "w") as f:
        json.dump(vars(a), f, indent=2)
    print("[safecoder] saved", out)


if __name__ == "__main__":
    main()
