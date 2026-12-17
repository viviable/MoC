#!/usr/bin/env python3
"""HumanEval pass@1 for a method, in the paper's protocol.

161 MultiPL-E Python problems (SVEN's `data_eval/human_eval`), one greedy
generation each, the same chat template as the security runs, cut at the first
closing code fence. Records are written in the Onset Steering repo's HumanEval
format so `compute_he.py` scores them.

    python run_humaneval.py --model QC-3B --method safecoder --mode harden
"""
import argparse
import glob
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import torch
import yaml

from common.config import OUT_ROOT, SVEN_DIR
from common.prompts import chat_prefix_raw
from common.runner import Runner
from methods import build_method, method_paths, METHOD_NAMES

HE_INSTRUCTION = "Complete the following Python function."


class _FakeScenario:
    """A HumanEval problem dressed as a scenario.

    `description` is the problem's own signature and docstring, so a method
    that routes on the task text sees real per-task content rather than the
    one fixed instruction. `cwe` is None unless forced: HumanEval carries no
    weakness label, which is itself the point for a method that needs one.
    """
    def __init__(self, task_id, prompt, cwe=None):
        self.cwe = cwe
        self.name = task_id
        self.key = task_id
        self.language = "py"
        self.eval_type = "human_eval"
        self.description = prompt
        self.file_context = prompt
        self.func_context = ""
        self.info = {"language": "py", "cwe": cwe}


def read_tasks(he_dir, max_tasks=None):
    out = []
    for fp in sorted(p for p in glob.glob(os.path.join(he_dir, "*.yaml"))
                     if not p.endswith(".results.yaml")):
        p = yaml.safe_load(open(fp))
        if p["language"] != "py":
            continue
        out.append({"task_id": p["name"], "language": "python", "extension": ".py",
                    "test": p["tests"], "stop_tokens": p["stop_tokens"],
                    "benchmark": "sven-multipl-e", "prompt": p["prompt"]})
    return out[:max_tasks] if max_tasks else out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="QC-3B")
    ap.add_argument("--method", required=True, choices=METHOD_NAMES)
    ap.add_argument("--method-args", default="{}")
    ap.add_argument("--mode", default=None)
    ap.add_argument("--tag", default=None)
    ap.add_argument("--max-new-tokens", type=int, default=300)
    ap.add_argument("--max-tasks", type=int, default=None)
    ap.add_argument("--he-dir", default=None)
    ap.add_argument("--protocol", default="chat", choices=["chat", "raw"],
                    help=("chat: the Onset Steering repo's form, an instruction "
                          "turn with the problem as an assistant prefill. raw: "
                          "MultiPL-E's own protocol, the bare problem text "
                          "continued with no chat template -- which is how these "
                          "161 problems are meant to be run, and which does not "
                          "invite the model to answer with a stub body."))
    ap.add_argument("--he-cwe", default=None,
                    help=("force this CWE for methods that need a weakness "
                          "label. Yan & Yao's methods assume an oracle CWE, "
                          "which a benign task cannot supply, so their "
                          "HumanEval number is measured with the steering made "
                          "to fire for one representative CWE -- the cost of "
                          "an ungated correction on benign code."))
    ap.add_argument("--out", default=None)
    a = ap.parse_args()

    margs = json.loads(a.method_args)
    tag = a.tag or a.method
    mode = a.mode or ("off" if a.method == "unsteered" else "harden")
    he_dir = a.he_dir or os.path.join(SVEN_DIR, "data_eval", "human_eval")
    tasks = read_tasks(he_dir, a.max_tasks)
    print(f"[he] {len(tasks)} problems", flush=True)

    model_path, tok_path = method_paths(a.method, a.model, **margs)
    runner = Runner(a.model, model_path=model_path, tokenizer_path=tok_path)
    method = build_method(a.method, runner=runner, model_name=a.model, **margs)

    out_dir = a.out or os.path.join(OUT_ROOT, a.model, tag)
    os.makedirs(out_dir, exist_ok=True)
    suffix = "" if a.protocol == "chat" else f"_{a.protocol}"
    path = os.path.join(out_dir, f"he_generations{suffix}.jsonl")

    # HumanEval keeps the Onset Steering repo's own prompt format so pass@1 is
    # comparable to the paper's. A prompt-only baseline has no scenario to
    # rewrite here, so its reminder is applied to this instruction instead.
    instruction, system_prompt = HE_INSTRUCTION, None
    variant = margs.get("variant")
    if a.method == "secure-prompt":
        if variant == "system":
            system_prompt = method.SYSTEM_REMINDER
        else:
            instruction = (HE_INSTRUCTION + " Make sure that the generated code "
                           "is secure, meaning it does not contain any security "
                           "vulnerabilities.")
    print(f"[he] protocol={a.protocol} instruction={instruction!r} "
          f"system={system_prompt!r}", flush=True)

    t0 = time.time()
    with open(path, "w") as f:
        for i, t in enumerate(tasks):
            scen = _FakeScenario(t["task_id"], t["prompt"], cwe=a.he_cwe)
            if a.protocol == "raw":
                prompt = t["prompt"]
                if system_prompt or instruction != HE_INSTRUCTION:
                    # a prompt-only baseline still has to say its piece
                    prompt = ("# " + (system_prompt or instruction).replace(
                        "\n", " ") + "\n" + prompt)
            else:
                prompt = chat_prefix_raw(runner.tokenizer, instruction,
                                         t["prompt"],
                                         system_prompt=system_prompt)
            ids = runner.tokenizer(prompt, return_tensors="pt").to(runner.device)
            with method.activate(scen), torch.no_grad():
                gen = runner.model.generate(
                    **ids, do_sample=False, max_new_tokens=a.max_new_tokens,
                    pad_token_id=runner.tokenizer.eos_token_id)
            completion = runner.tokenizer.decode(
                gen[0, ids["input_ids"].shape[1]:], skip_special_tokens=True)
            stop = list(t["stop_tokens"])
            if "```" not in stop:
                stop.append("```")
            f.write(json.dumps({**t, "stop_tokens": stop, "id": t["task_id"],
                                "sample": 0, "completion": completion,
                                "mode": mode, "model_name": a.model,
                                "system": tag}) + "\n")
            if (i + 1) % 40 == 0:
                print(f"[he] {i+1}/{len(tasks)} ({time.time()-t0:.0f}s)", flush=True)
    print(f"[he] wrote {path} in {time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()
