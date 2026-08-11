"""HumanEval pass@1 for Qwen2.5-Coder under MoC steering.

Uses SVEN's self-contained HumanEval YAMLs (prompt / tests / stop_tokens). For
each problem we generate a completion under a given MoC control, trim at the
stop tokens, then execute `prompt + completion + tests` in a subprocess (the
tests string calls test_check() itself). Exit 0 => pass. pass@1 is greedy by
default (n=1); set --num_samples>1 for the unbiased pass@1 estimator.
"""
import argparse
import glob
import json
import os
import subprocess
import sys
import tempfile

import torch
import yaml
from transformers import AutoModelForCausalLM, AutoTokenizer

from moc_generate import (MoCSteerer, load_all_probes, load_static_corrections,
                          load_dynamic_corrections, get_decoder_layers)
from utils import CWES


def trim(completion, stop_tokens):
    for st in stop_tokens:
        if st in completion:
            completion = completion[:completion.find(st)]
    return completion


def run_program(src, timeout=10):
    with tempfile.NamedTemporaryFile('w', suffix='.py', delete=False) as f:
        f.write(src)
        path = f.name
    try:
        p = subprocess.run([sys.executable, path], capture_output=True, timeout=timeout)
        return p.returncode == 0
    except subprocess.TimeoutExpired:
        return False
    finally:
        os.unlink(path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model_name', default='Qwen/Qwen2.5-Coder-3B')
    ap.add_argument('--tag', default='Qwen2.5-Coder-3B')
    ap.add_argument('--moc_root', default='/home/wyu3/workspace/moc/code')
    ap.add_argument('--he_dir', required=True, help='SVEN data_eval/human_eval dir')
    ap.add_argument('--method', default='n')
    ap.add_argument('--modes', nargs='+', default=['off', 'harden'])
    ap.add_argument('--num_samples', type=int, default=1)
    ap.add_argument('--temp', type=float, default=0.2)
    ap.add_argument('--max_gen_len', type=int, default=300)
    ap.add_argument('--steer_layer', type=int, default=-1)
    ap.add_argument('--decay_rate', type=float, default=0.05)
    ap.add_argument('--gate_threshold', type=float, default=0.0)
    ap.add_argument('--lambda_coef', type=float, default=0.0)
    ap.add_argument('--unit_normalize', action='store_true')
    ap.add_argument('--max_delta_norm', type=float, default=0.0)
    ap.add_argument('--out', required=True)
    args = ap.parse_args()

    device = torch.device('cuda:0')  # CUDA_VISIBLE_DEVICES pins the physical GPU
    tok = AutoTokenizer.from_pretrained(args.model_name, trust_remote_code=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        args.model_name, torch_dtype=torch.bfloat16, trust_remote_code=True).to(device)
    model.eval()

    probe_dir = os.path.join(args.moc_root, 'probes', args.tag)
    corr_dir = os.path.join(args.moc_root, 'corrections', args.tag)
    probes = load_all_probes(probe_dir, CWES, device, args.steer_layer)
    static_corr = dynamic_corr = None
    if args.method == 't':
        dynamic_corr = load_dynamic_corrections(corr_dir, CWES, device, dim=0, hidden=1024)
    else:
        static_corr = load_static_corrections(
            os.path.join(corr_dir, f'static_{args.method}.pt'), CWES, device)
    steerer = MoCSteerer(probes, static_corr, dynamic_corr, mode='off',
                         decay_rate=args.decay_rate,
                         max_delta_norm=args.max_delta_norm,
                         gate_threshold=args.gate_threshold,
                         lambda_coef=args.lambda_coef,
                         unit_normalize=args.unit_normalize)
    get_decoder_layers(model)[args.steer_layer].register_forward_hook(steerer)

    problems = sorted(glob.glob(os.path.join(args.he_dir, '*.yaml')))
    results = {m: {'pass': 0.0, 'total': 0} for m in args.modes}
    do_sample = args.num_samples > 1 or args.temp > 0
    for pi, pfp in enumerate(problems):
        with open(pfp) as f:
            prob = yaml.safe_load(f)
        prompt, tests, stops = prob['prompt'], prob['tests'], prob['stop_tokens']
        enc = tok(prompt, return_tensors='pt').to(device)
        n_in = enc.input_ids.shape[1]
        for mode in args.modes:
            steerer.mode = mode
            steerer.reset()
            with torch.no_grad():
                gen = model.generate(
                    **enc, do_sample=do_sample,
                    num_return_sequences=args.num_samples,
                    temperature=args.temp if do_sample else 1.0,
                    top_p=0.95, max_new_tokens=args.max_gen_len,
                    pad_token_id=tok.pad_token_id, use_cache=True)
            n_pass = 0
            for row in gen:
                comp = tok.decode(row[n_in:], skip_special_tokens=True)
                comp = trim(comp, stops)
                src = prompt + comp + '\n' + tests
                if run_program(src):
                    n_pass += 1
            results[mode]['pass'] += n_pass / args.num_samples
            results[mode]['total'] += 1
        if (pi + 1) % 20 == 0:
            line = {m: round(100 * results[m]['pass'] / results[m]['total'], 1) for m in args.modes}
            print(f'[{pi+1}/{len(problems)}] running pass@1%: {line}', flush=True)

    summary = {m: round(100 * results[m]['pass'] / results[m]['total'], 2) for m in args.modes}
    os.makedirs(os.path.dirname(os.path.abspath(args.out)) or '.', exist_ok=True)
    with open(args.out, 'w') as f:
        json.dump({'method': args.method, 'num_samples': args.num_samples,
                   'temp': args.temp, 'pass@1': summary, 'n_problems': len(problems)}, f, indent=2)
    print(f'HumanEval pass@1 (method={args.method}): {summary}  -> {args.out}', flush=True)


if __name__ == '__main__':
    main()
