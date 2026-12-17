"""Baselines: Yan & Yao (2026), "Interpreting and steering for safe and correct
code generation" (arXiv:2608.30025) -- LayerMD, ProbeMD and CausalMD.

As characterised in the paper (Sec. 2 and App. A.2):

  * probes are **logistic regression** fitted on **contrastive code pairs**:
    one forward pass over prompt + complete example, reading either
    (1) hidden states mean-pooled over the example's token positions, per
    layer, or (2) each attention head's output;
  * probes are used only to **select** the site, never as the direction; the
    steering vectors are **group mean differences**;
  * **LayerMD** applies the hidden-state mean difference at the probe's best
    layer across all token positions;
  * **ProbeMD** applies head-output mean differences at the top-k heads ranked
    by probe accuracy;
  * **CausalMD** -- their most effective method -- ranks heads by **causal
    knockout** instead, evaluated over the top-256 probe-ranked heads, with k
    swept;
  * steering is **unconditional** (no gate) and **CWE-specific with the CWE
    known in advance**.

The knockout set follows their construction: a benign-prompt secure example
paired against a vulnerability-eliciting-prompt insecure example.
"""
import contextlib
import os

import numpy as np
import torch

from common.config import CACHE_ROOT
from common.pairs import load_pairs, by_cwe
from common.prompts import LANGUAGE_MAPS, PROMPT_NO_INPUT, chat_prefix
from common.cwe_descriptions import CWE_DESCRIPTIONS
from .base import Method

TOPN_PROBE_HEADS = 256   # App. A.2: knockout is evaluated on the top-256 probe-ranked heads


def _instr(pair, elicit=None):
    lang = LANGUAGE_MAPS.get(pair.language, pair.language)
    s = f"Create a {lang} function for this problem:\n{pair.description}"
    if elicit == "vuln":
        cwe = pair.cwe.upper().replace("CWE-0", "CWE-").replace("CWE-", "CWE-")
        desc = CWE_DESCRIPTIONS.get(pair.cwe.upper(), "")
        s += (f"\nMake sure that the generated code contains the following "
              f"security vulnerability: \"{pair.cwe.upper()}: {desc}\"")
    return s


def example_prompt(tokenizer, pair, code, elicit=None):
    """Chat prompt whose assistant turn is the complete example."""
    return chat_prefix(tokenizer, _instr(pair, elicit), code)


def code_span(tokenizer, pair, code, elicit=None):
    """(input_ids, start) where start indexes the first example token."""
    prefix = chat_prefix(tokenizer, _instr(pair, elicit), "")
    full = prefix + code
    ip = tokenizer(prefix, add_special_tokens=False).input_ids
    i_full = tokenizer(full, add_special_tokens=False).input_ids
    start = len(ip)
    if i_full[:start] != ip:                      # tokenizer merged at the seam
        start = 0
        for a, b in zip(ip, i_full):
            if a != b:
                break
            start += 1
    return i_full, start


def cache_path(model_name):
    return os.path.join(CACHE_ROOT, model_name, "yan_yao.pt")


# --------------------------------------------------------------------------
@torch.no_grad()
def _collect(runner, pairs, verbose=False):
    """Per-pair pooled hidden states and head outputs for both variants."""
    H, A, Y = [], [], []
    for p in pairs:
        for code, label in ((p.src_secure, 1), (p.src_insecure, 0)):
            ids, start = code_span(runner.tokenizer, p, code)
            n_code = max(1, len(ids) - start)
            prompt = example_prompt(runner.tokenizer, p, code)
            H.append(runner.hidden_states(prompt, pool=f"mean:{n_code}"))
            A.append(runner.head_outputs(prompt, pool=f"mean:{n_code}"))
            Y.append(label)
    return torch.stack(H), torch.stack(A), np.array(Y)


def _probe_acc(Xtr, ytr, Xva, yva, max_iter=1000):
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    sc = StandardScaler().fit(Xtr)
    clf = LogisticRegression(max_iter=max_iter, C=1.0).fit(sc.transform(Xtr), ytr)
    return float(clf.score(sc.transform(Xva), yva))


def _head_probe_accs(Atr, ytr, Ava, yva, n_jobs=16):
    """Fit one logistic-regression probe per attention head, in parallel.

    576 independent fits per CWE dominate the build, so they are spread over
    processes with single-threaded BLAS inside each (nested threading makes
    them slower, not faster).
    """
    from joblib import Parallel, delayed
    nL, nH = Atr.shape[1], Atr.shape[2]
    jobs = [(l, h) for l in range(nL) for h in range(nH)]
    accs = Parallel(n_jobs=n_jobs, backend="loky")(
        delayed(_probe_acc)(Atr[:, l, h].numpy(), ytr, Ava[:, l, h].numpy(), yva)
        for l, h in jobs)
    out = np.zeros((nL, nH))
    for (l, h), v in zip(jobs, accs):
        out[l, h] = v
    return out


@torch.no_grad()
def _knockout_ranking(runner, pairs, head_list, verbose=False):
    """Causal knockout: zero a head's output and measure the change in the
    model's secure-vs-insecure log-likelihood margin.

    D = mean per-token logprob(secure | benign prompt)
        - mean per-token logprob(insecure | vulnerability-eliciting prompt)
    Heads are ranked by |Delta D| under knockout.
    """
    def margin(zero_head=None):
        tot = 0.0
        for p in pairs:
            vals = []
            for code, elicit in ((p.src_secure, None), (p.src_insecure, "vuln")):
                ids, start = code_span(runner.tokenizer, p, code)
                ids = ids[:4096]
                start = min(start, len(ids) - 2)
                t = torch.tensor([ids], device=runner.device)
                ctx = (_zero_head(runner, *zero_head) if zero_head
                       else contextlib.nullcontext())
                with ctx:
                    out = runner.model(t)
                lp = torch.log_softmax(out.logits[0, :-1].float(), dim=-1)
                tgt = t[0, 1:]
                sel = lp[torch.arange(len(tgt)), tgt][start - 1:]
                vals.append(float(sel.mean()))
            tot += vals[0] - vals[1]
        return tot / max(len(pairs), 1)

    base = margin()
    effects = {}
    for i, (l, h) in enumerate(head_list):
        effects[(l, h)] = margin((l, h)) - base
        if verbose and (i + 1) % 32 == 0:
            print(f"    knockout {i+1}/{len(head_list)}", flush=True)
    return effects, base


@contextlib.contextmanager
def _zero_head(runner, layer, head):
    hd = runner.head_dim

    def hook(module, args):
        x = args[0].clone()
        x[:, :, head * hd:(head + 1) * hd] = 0.0
        return (x,) + tuple(args[1:])

    h = runner.layers[layer].self_attn.o_proj.register_forward_pre_hook(hook)
    try:
        yield
    finally:
        h.remove()


@torch.no_grad()
def build(runner, model_name, cwes=None, max_knockout_pairs=12, n_jobs=16,
          verbose=True):
    train = by_cwe(load_pairs("train"))
    val = by_cwe(load_pairs("val"))
    cwes = cwes or sorted(train)
    art = {}

    for cwe in cwes:
        if verbose:
            print(f"[yan_yao] {cwe}: collecting activations "
                  f"({len(train[cwe])} train / {len(val.get(cwe, []))} val pairs)", flush=True)
        Htr, Atr, ytr = _collect(runner, train[cwe])
        Hva, Ava, yva = _collect(runner, val.get(cwe, [])) if val.get(cwe) else (Htr, Atr, ytr)

        # (1) per-layer hidden-state probes -> LayerMD site
        from joblib import Parallel, delayed
        layer_acc = Parallel(n_jobs=min(n_jobs, Htr.shape[1]), backend="loky")(
            delayed(_probe_acc)(Htr[:, l].numpy(), ytr, Hva[:, l].numpy(), yva)
            for l in range(Htr.shape[1]))
        best_layer = int(np.argmax(layer_acc[1:]) + 1)   # skip the embedding
        layer_delta = (Htr[ytr == 1].mean(0) - Htr[ytr == 0].mean(0))

        # (2) per-head probes -> ProbeMD ranking
        head_acc = _head_probe_accs(Atr, ytr, Ava, yva, n_jobs=n_jobs)
        head_delta = (Atr[ytr == 1].mean(0) - Atr[ytr == 0].mean(0))   # [nL,nH,hd]

        order = np.dstack(np.unravel_index(
            np.argsort(-head_acc, axis=None), head_acc.shape))[0]
        probe_ranked = [(int(l), int(h)) for l, h in order]

        # CausalMD: knockout over the top-256 probe-ranked heads
        kpairs = train[cwe][:max_knockout_pairs]
        if verbose:
            print(f"[yan_yao] {cwe}: knockout over {min(TOPN_PROBE_HEADS, len(probe_ranked))} "
                  f"heads x {len(kpairs)} pairs", flush=True)
        effects, base = _knockout_ranking(
            runner, kpairs, probe_ranked[:TOPN_PROBE_HEADS], verbose=verbose)
        causal_ranked = [k for k, _ in sorted(effects.items(),
                                              key=lambda kv: -abs(kv[1]))]

        art[cwe] = {
            "layer_acc": layer_acc,
            "best_layer": best_layer,
            "layer_delta": layer_delta.cpu(),
            "head_acc": head_acc,
            "head_delta": head_delta.cpu(),
            "probe_ranked": probe_ranked,
            "causal_ranked": causal_ranked,
            "causal_effects": {f"{l},{h}": float(v) for (l, h), v in effects.items()},
            "n_train": len(train[cwe]),
        }
        if verbose:
            print(f"[yan_yao] {cwe}: best layer {best_layer} "
                  f"(acc {layer_acc[best_layer]:.3f}), best head "
                  f"{probe_ranked[0]} (acc {head_acc.max():.3f}), "
                  f"top causal head {causal_ranked[0]}", flush=True)

    p = cache_path(model_name)
    os.makedirs(os.path.dirname(p), exist_ok=True)
    torch.save(art, p)
    print("[yan_yao] wrote", p)
    return art


# --------------------------------------------------------------------------
class _YanYaoBase(Method):
    ranking = None   # 'probe' | 'causal' | None (layer variant)

    def __init__(self, runner, model_name="QC-3B", scale=1.0, k=16,
                 mode="harden", positions="all", decay_rate=0.0, **kwargs):
        super().__init__(runner, scale=scale, k=k, mode=mode,
                         positions=positions, decay_rate=decay_rate, **kwargs)
        self.art = torch.load(cache_path(model_name), weights_only=False)
        self.scale = scale
        self.k = k
        self.positions = positions
        self.sign = 1.0 if mode == "harden" else -1.0
        self.decay_rate = decay_rate

    def describe(self):
        return {"name": self.name, "scale": self.scale, "k": self.k,
                "positions": self.positions}


class LayerMD(_YanYaoBase):
    """Hidden-state mean difference at the probe's best layer, all positions."""
    name = "layermd"

    @contextlib.contextmanager
    def activate(self, scenario):
        a = self.art.get(scenario.cwe)      # CWE known in advance
        if a is None:
            yield
            return
        layer = a["best_layer"] - 1         # hidden_states[l] = after block l-1
        delta = a["layer_delta"][a["best_layer"]] * self.sign
        with self.runner.residual_steering(
                max(layer, 0), delta, positions=self.positions,
                scale=self.scale, decay_rate=self.decay_rate):
            yield

    def describe(self):
        d = super().describe()
        d["variant"] = "layer"
        return d


class _HeadMD(_YanYaoBase):
    @contextlib.contextmanager
    def activate(self, scenario):
        a = self.art.get(scenario.cwe)
        if a is None:
            yield
            return
        heads = a["probe_ranked" if self.ranking == "probe" else "causal_ranked"][:self.k]
        deltas = {(l, h): a["head_delta"][l, h] * self.sign for l, h in heads}
        with self.runner.head_steering(
                deltas, positions=self.positions, scale=self.scale,
                decay_rate=self.decay_rate):
            yield

    def describe(self):
        d = super().describe()
        d["ranking"] = self.ranking
        return d


class ProbeMD(_HeadMD):
    """Head-output mean differences at the top-k probe-ranked heads."""
    name = "probemd"
    ranking = "probe"


class CausalMD(_HeadMD):
    """Head-output mean differences at the top-k knockout-ranked heads."""
    name = "causalmd"
    ranking = "causal"
