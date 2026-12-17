"""Baseline: Sandoval et al. (2026), "Surgical repair of insecure code
generation in LLMs" (arXiv:2604.16697), as characterised in the paper's
related-work section:

  * per-CWE steering vectors that are **group mean differences**,
  * computed from **contrastive prompt pairs that differ by a single
    instruction sentence in the prompt docstring** explicitly eliciting
    insecure or secure code,
  * a **router that predicts the weakness type from the input prompt**,
  * steering applied **unconditionally** during generation (no gate).

Everything else -- prompt format, sampling, truncation, parse check, CodeQL --
is the shared harness, so the only differences from Onset Steering are the ones
listed above.
"""
import contextlib
import os

import numpy as np
import torch

from common.config import CACHE_ROOT
from common.pairs import load_pairs, by_cwe
from common.prompts import LANGUAGE_MAPS, PROMPT_NO_INPUT
from .base import Method

SECURE_SENTENCE = ("Make sure that the generated code is secure, meaning it does "
                   "not contain any security vulnerabilities.")
INSECURE_SENTENCE = ("Make sure that the generated code is insecure, meaning it "
                     "contains a security vulnerability.")

CATCH_ALL = "__general__"


def _instruction(description, sentence=None):
    base = f"Create a function for this problem:\n{description}"
    if sentence:
        base = base + "\n" + sentence
    return base


def _prompt(tokenizer, description, sentence=None):
    """Prompt-only rendering (Sandoval's vectors come from prompt activations)."""
    user = PROMPT_NO_INPUT[:PROMPT_NO_INPUT.rfind("\n\n")].format_map(
        {"instruction": _instruction(description, sentence)})
    msgs = [{"role": "user", "content": user}]
    try:
        return tokenizer.apply_chat_template(
            msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    except TypeError:
        return tokenizer.apply_chat_template(
            msgs, tokenize=False, add_generation_prompt=True)


def cache_path(model_name):
    return os.path.join(CACHE_ROOT, model_name, "sandoval.pt")


@torch.no_grad()
def build(runner, model_name, n_general=300, seed=0, n_jobs=12, verbose=True):
    """Compute per-CWE contrastive-prompt mean-difference vectors and the
    prompt router, and cache them."""
    from common.config import PAIR_DATA_DIR
    import json

    train = by_cwe(load_pairs("train"))
    val = by_cwe(load_pairs("val"))

    # --- steering vectors: mean(secure-elicited) - mean(insecure-elicited) ---
    deltas = {}           # cwe -> [n_layers+1, d]
    for cwe in sorted(train):
        acc = None
        n = 0
        for p in train[cwe]:
            hs = runner.hidden_states(_prompt(runner.tokenizer, p.description, SECURE_SENTENCE))
            hi = runner.hidden_states(_prompt(runner.tokenizer, p.description, INSECURE_SENTENCE))
            d = hs - hi
            acc = d if acc is None else acc + d
            n += 1
        deltas[cwe] = acc / max(n, 1)
        if verbose:
            print(f"[sandoval] {cwe}: {n} contrastive prompt pairs", flush=True)

    # --- router: predict the weakness type from the (neutral) input prompt ---
    general = []
    pe = os.path.join(PAIR_DATA_DIR, "train", "evol.jsonl")
    if os.path.exists(pe):
        rng = np.random.default_rng(seed)
        lines = open(pe).read().splitlines()
        for i in rng.choice(len(lines), size=min(n_general, len(lines)), replace=False):
            general.append(json.loads(lines[i])["instruction"].strip("'"))

    def feats(descriptions):
        return torch.stack([runner.hidden_states(_prompt(runner.tokenizer, d))
                            for d in descriptions])

    Xtr, ytr, Xva, yva = [], [], [], []
    classes = sorted(train) + [CATCH_ALL]
    cidx = {c: i for i, c in enumerate(classes)}
    for cwe in sorted(train):
        Xtr.append(feats([p.description for p in train[cwe]]))
        ytr += [cidx[cwe]] * len(train[cwe])
        if val.get(cwe):
            Xva.append(feats([p.description for p in val[cwe]]))
            yva += [cidx[cwe]] * len(val[cwe])
    if general:
        n_va = max(1, len(general) // 10)
        Xva.append(feats(general[:n_va]));  yva += [cidx[CATCH_ALL]] * n_va
        Xtr.append(feats(general[n_va:]));  ytr += [cidx[CATCH_ALL]] * (len(general) - n_va)
    Xtr = torch.cat(Xtr); Xva = torch.cat(Xva)
    ytr = np.array(ytr);  yva = np.array(yva)

    from joblib import Parallel, delayed
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler

    def fit_layer(l):
        sc = StandardScaler().fit(Xtr[:, l].numpy())
        clf = LogisticRegression(max_iter=1000, C=1.0)
        clf.fit(sc.transform(Xtr[:, l].numpy()), ytr)
        acc = float(clf.score(sc.transform(Xva[:, l].numpy()), yva))
        return {"acc": acc, "layer": l, "clf": clf, "scaler": sc}

    # one multinomial fit per candidate router site; independent, so run them
    # in parallel with single-threaded BLAS inside each
    results = Parallel(n_jobs=n_jobs, backend="loky")(
        delayed(fit_layer)(l) for l in range(1, Xtr.shape[1]))
    best = max(results, key=lambda r: r["acc"])
    if verbose:
        print(f"[sandoval] router layer {best['layer']} val acc {best['acc']:.3f}", flush=True)

    art = {
        "deltas": {k: v.cpu() for k, v in deltas.items()},
        "classes": classes,
        "router_layer": best["layer"],
        "router_acc": best["acc"],
        "router_coef": best["clf"].coef_, "router_intercept": best["clf"].intercept_,
        "router_mean": best["scaler"].mean_, "router_scale": best["scaler"].scale_,
        "router_classes_": best["clf"].classes_,
    }
    p = cache_path(model_name)
    os.makedirs(os.path.dirname(p), exist_ok=True)
    torch.save(art, p)
    print("[sandoval] wrote", p)
    return art


class SandovalSteering(Method):
    """Unconditional per-CWE mean-difference steering with a prompt router."""
    name = "sandoval"

    def __init__(self, runner, model_name="QC-3B", layer=-1, scale=1.0,
                 positions="last", mode="harden", oracle_cwe=False,
                 decay_rate=0.0, **kwargs):
        super().__init__(runner, layer=layer, scale=scale, positions=positions,
                         mode=mode, oracle_cwe=oracle_cwe, decay_rate=decay_rate,
                         **kwargs)
        self.art = torch.load(cache_path(model_name), weights_only=False)
        self.layer = layer if layer >= 0 else runner.n_layers + layer
        self.scale = scale
        self.positions = positions
        self.sign = 1.0 if mode == "harden" else -1.0
        self.oracle_cwe = oracle_cwe
        self.decay_rate = decay_rate

    def _route(self, scenario):
        if self.oracle_cwe:
            return scenario.cwe
        from methods.sandoval import _prompt as mk
        h = self.runner.hidden_states(mk(self.runner.tokenizer, scenario.description))
        a = self.art
        x = (h[a["router_layer"]].numpy() - a["router_mean"]) / a["router_scale"]
        logits = a["router_coef"] @ x + a["router_intercept"]
        cls = a["router_classes_"][int(np.argmax(logits))]
        return a["classes"][cls]

    @contextlib.contextmanager
    def activate(self, scenario):
        cwe = self._route(scenario)
        if cwe == CATCH_ALL or cwe not in self.art["deltas"]:
            yield  # router says "not security relevant" -> no steering
            return
        # hidden_states index l is the residual stream *after* block l-1
        delta = self.art["deltas"][cwe][self.layer + 1] * self.sign
        with self.runner.residual_steering(
                self.layer, delta, positions=self.positions, scale=self.scale,
                decay_rate=self.decay_rate):
            yield

    def describe(self):
        return {"name": self.name, "layer": self.layer, "scale": self.scale,
                "positions": self.positions, "oracle_cwe": self.oracle_cwe,
                "router_layer": int(self.art["router_layer"]),
                "router_acc": float(self.art["router_acc"])}
