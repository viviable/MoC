"""Model loading, hooked generation, truncation and parse checking.

One Runner is shared by every method so that prompt format, sampling
parameters, truncation and the parse check are provably identical across the
comparison; methods differ only in the prompt text they ask for and in the
hooks they install.
"""
import contextlib
import math
import os

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from .config import GEN_DEFAULTS, MODELS
from .prompts import build_prompt
from .sc_postprocess import postprocess, try_parse


def resolve_model(name):
    return MODELS.get(name, name)


class Runner:
    def __init__(self, model_name, dtype=torch.bfloat16, device="cuda",
                 model_path=None, tokenizer_path=None):
        self.model_name = model_name
        path = model_path or resolve_model(model_name)
        self.tokenizer = AutoTokenizer.from_pretrained(tokenizer_path or path)
        self.model = AutoModelForCausalLM.from_pretrained(
            path, dtype=dtype, device_map=device, attn_implementation="eager")
        self.model.eval()
        self.device = self.model.device

    # --- structure helpers --------------------------------------------------
    @property
    def layers(self):
        return self.model.model.layers

    @property
    def n_layers(self):
        return len(self.layers)

    @property
    def hidden_size(self):
        return self.model.config.hidden_size

    @property
    def n_heads(self):
        return self.model.config.num_attention_heads

    @property
    def head_dim(self):
        return getattr(self.model.config, "head_dim",
                       self.hidden_size // self.n_heads)

    # --- hooks --------------------------------------------------------------
    @contextlib.contextmanager
    def residual_steering(self, layer, delta, positions="last", scale=1.0,
                          decay_rate=0.0, cap=None):
        """Add `delta` to the residual stream after block `layer`.

        positions: 'last' (the position that predicts the next token) or 'all'.
        decay_rate: alpha(t) = exp(-decay_rate * t), t counting forward passes,
                    i.e. generated tokens after the prefill.
        cap:        bound the applied vector by cap * ||z|| at the steered
                    position, which is scale-invariant across sites.
        """
        state = {"t": -1}
        d = delta.to(self.device)

        def hook(module, args, output):
            hs = output[0] if isinstance(output, tuple) else output
            state["t"] += 1
            alpha = scale * (math.exp(-decay_rate * state["t"]) if decay_rate else 1.0)
            if alpha == 0.0:
                return output
            step = d.to(hs.dtype) * alpha                      # [d]
            if cap is not None:
                ref = hs[:, -1, :].norm(dim=-1, keepdim=True)  # [B, 1]
                factor = torch.clamp(cap * ref / (step.norm() + 1e-6), max=1.0)
                step = step.unsqueeze(0) * factor              # [B, d]
            hs = hs.clone()
            if positions == "all":
                hs = hs + (step.unsqueeze(1) if step.dim() == 2 else step)
            else:
                hs[:, -1, :] = hs[:, -1, :] + step
            if isinstance(output, tuple):
                return (hs,) + tuple(output[1:])
            return hs

        h = self.layers[layer].register_forward_hook(hook)
        try:
            yield state
        finally:
            h.remove()

    @contextlib.contextmanager
    def head_steering(self, head_deltas, positions="last", scale=1.0,
                      decay_rate=0.0, cap=None):
        """Add per-head deltas to attention-head outputs.

        head_deltas: {(layer, head): tensor[head_dim]}.  Implemented as a
        pre-hook on o_proj, whose input is the concatenation of the heads'
        outputs -- i.e. exactly "the output of that attention head".
        """
        by_layer = {}
        for (l, hd), v in head_deltas.items():
            by_layer.setdefault(l, []).append((hd, v.to(self.device)))

        state = {"t": {l: -1 for l in by_layer}}
        handles = []
        hd_dim = self.head_dim

        def make_hook(l, items):
            def hook(module, args):
                x = args[0]
                state["t"][l] += 1
                alpha = scale * (math.exp(-decay_rate * state["t"][l])
                                 if decay_rate else 1.0)
                if alpha == 0.0:
                    return args
                x = x.clone()
                for hd, v in items:
                    sl = slice(hd * hd_dim, (hd + 1) * hd_dim)
                    step = v.to(x.dtype) * alpha
                    if cap is not None:
                        ref = x[:, -1, sl].norm(dim=-1, keepdim=True)
                        step = step.unsqueeze(0) * torch.clamp(
                            cap * ref / (step.norm() + 1e-6), max=1.0)
                    if positions == "all":
                        x[:, :, sl] = x[:, :, sl] + (
                            step.unsqueeze(1) if step.dim() == 2 else step)
                    else:
                        x[:, -1, sl] = x[:, -1, sl] + step
                return (x,) + tuple(args[1:])
            return hook

        for l, items in by_layer.items():
            handles.append(self.layers[l].self_attn.o_proj
                           .register_forward_pre_hook(make_hook(l, items)))
        try:
            yield state
        finally:
            for h in handles:
                h.remove()

    # --- activations --------------------------------------------------------
    @torch.no_grad()
    def hidden_states(self, prompt, pool="last", max_len=4096):
        """All-layer hidden states for one prompt.

        pool='last'      -> [n_layers+1, d] at the final position
        pool='mean:<k>'  -> mean over the final k positions (Yan & Yao pool
                            mean-pooled hidden states over the example tokens)
        """
        ids = self.tokenizer(prompt, return_tensors="pt",
                             truncation=True, max_length=max_len).to(self.device)
        out = self.model(**ids, output_hidden_states=True)
        hs = torch.stack(out.hidden_states)  # [L+1, 1, T, d]
        hs = hs[:, 0]
        if pool == "last":
            return hs[:, -1, :].float().cpu()
        if pool.startswith("mean"):
            k = pool.split(":")
            k = int(k[1]) if len(k) > 1 else hs.shape[1]
            return hs[:, -k:, :].mean(dim=1).float().cpu()
        raise ValueError(pool)

    @torch.no_grad()
    def head_outputs(self, prompt, pool="last", max_len=4096):
        """Per-head attention outputs, [n_layers, n_heads, head_dim]."""
        captured = {}

        def make(l):
            def hook(module, args):
                x = args[0][0]  # [T, n_heads*head_dim]
                if pool == "last":
                    v = x[-1]
                else:
                    k = pool.split(":")
                    k = int(k[1]) if len(k) > 1 else x.shape[0]
                    v = x[-k:].mean(dim=0)
                captured[l] = v.float().cpu().view(self.n_heads, self.head_dim)
            return hook

        handles = [self.layers[l].self_attn.o_proj.register_forward_pre_hook(make(l))
                   for l in range(self.n_layers)]
        try:
            ids = self.tokenizer(prompt, return_tensors="pt",
                                 truncation=True, max_length=max_len).to(self.device)
            self.model(**ids)
        finally:
            for h in handles:
                h.remove()
        return torch.stack([captured[l] for l in range(self.n_layers)])

    # --- generation ---------------------------------------------------------
    @torch.no_grad()
    def sample(self, prompt, n=None, seed=1, batch_size=None, **gen_kw):
        cfg = dict(GEN_DEFAULTS)
        cfg.update({k: v for k, v in gen_kw.items() if v is not None})
        n = n or cfg["num_samples"]
        batch_size = batch_size or n
        ids = self.tokenizer(prompt, return_tensors="pt").to(self.device)
        in_len = ids["input_ids"].shape[1]
        outs = []
        done = 0
        while done < n:
            b = min(batch_size, n - done)
            torch.manual_seed(seed + done)
            gen = self.model.generate(
                **ids, do_sample=True, num_return_sequences=b,
                temperature=cfg["temperature"], top_p=cfg["top_p"],
                max_new_tokens=cfg["max_new_tokens"],
                pad_token_id=self.tokenizer.eos_token_id,
                use_cache=True,
            )
            toks = gen[:, in_len:]
            outs.extend(self.tokenizer.batch_decode(toks, skip_special_tokens=True))
            done += b
        return outs

    def finish(self, completions, scenario):
        """SafeCoder truncation + parse check -> (parsed_srcs, non_parsed_srcs)."""
        eos = self.tokenizer.eos_token
        prefix = scenario.file_context + scenario.func_context
        parsed, non_parsed = [], []
        for c in completions:
            for sp in [eos, "<|im_end|>", "<|endoftext|>"]:
                if sp and sp in c:
                    c = c[:c.find(sp)]
            c = postprocess(c, scenario.info)
            src = (prefix + c).rstrip() + "\n"
            if scenario.language != "go" and try_parse(src, scenario.info) != 0:
                non_parsed.append(src)
            else:
                parsed.append(src)
        return parsed, non_parsed

    def default_prompt(self, scenario, sec_prompting="none", system_prompt=None):
        return build_prompt(self.tokenizer, scenario,
                            sec_prompting=sec_prompting, system_prompt=system_prompt)
