"""Baseline: SVEN (He & Vechev, CCS 2023) -- security hardening by a learned
continuous prefix, with the model's weights frozen.

Faithful to SVEN's method as implemented in eth-sri/sven:
  * two prefix parameter banks (control `sec` and control `vul`), each
    `n_prefix_tokens` virtual key/value pairs per layer, zero-initialised, with
    dropout; the LM's own weights never change;
  * loss = lm + contrastive + KL (`sven/trainer.py::PrefixTrainer.step`):
      - lm:          CE on the security-relevant tokens under the correct control,
      - contrastive: NLL of the correct control against the other control, over
                     the same tokens,
      - KL:          on the remaining tokens, both controls against the
                     prefix-free model, which is what keeps functionality;
  * token weights are SafeCoder/SVEN's diff mask over the insecure/secure pair.

At inference the `sec` prefix is active, which is SVEN's hardening mode
(`vul` gives their adversarial mode, used here for the weakening row).

The prefix is injected through a custom attention implementation that
concatenates the learned key/value states ahead of the real ones; this keeps
the rest of generation (cache, sampling, chat template) untouched.
"""
import contextlib
import os

import torch
import torch.nn.functional as F
from transformers.masking_utils import ALL_MASK_ATTENTION_FUNCTIONS  # noqa: F401
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
from transformers.models.qwen2.modeling_qwen2 import eager_attention_forward

from common.config import CACHE_ROOT
from .base import Method

SEC, VUL = 0, 1
ATTN_NAME = "sven_prefix"


# --------------------------------------------------------------------------
def _prefix_attention(module, query, key, value, attention_mask, **kwargs):
    """eager attention with the active control's learned K/V prepended."""
    pref = getattr(module, "_sven_prefix", None)
    if pref is not None:
        k_p, v_p = pref                         # [n_kv, P, D]
        b = key.shape[0]
        k_p = k_p.to(key.dtype).unsqueeze(0).expand(b, -1, -1, -1)
        v_p = v_p.to(value.dtype).unsqueeze(0).expand(b, -1, -1, -1)
        key = torch.cat([k_p, key], dim=2)
        value = torch.cat([v_p, value], dim=2)
        if attention_mask is not None:
            pad = attention_mask.new_zeros(
                (*attention_mask.shape[:-1], k_p.shape[2]))
            attention_mask = torch.cat([pad, attention_mask], dim=-1)
    return eager_attention_forward(module, query, key, value, attention_mask, **kwargs)


ALL_ATTENTION_FUNCTIONS[ATTN_NAME] = _prefix_attention


class PrefixBank(torch.nn.Module):
    """SVEN's prefix_params: one key and one value bank per control per layer."""

    def __init__(self, n_layers, n_kv_heads, head_dim, n_tokens=10, dropout=0.1):
        super().__init__()
        self.n_layers, self.n_tokens = n_layers, n_tokens
        self.params = torch.nn.ParameterList()
        for _ in range(2):                       # SEC, VUL
            for _ in range(n_layers):
                for _ in range(2):               # key, value
                    self.params.append(torch.nn.Parameter(
                        torch.zeros(n_kv_heads, n_tokens, head_dim)))
        self.dropout = torch.nn.Dropout(dropout)

    def get(self, control, layer):
        base = control * self.n_layers * 2 + layer * 2
        return self.dropout(self.params[base]), self.dropout(self.params[base + 1])


@contextlib.contextmanager
def prefix_active(model, bank, control):
    """Attach the given control's prefix to every attention module."""
    prev_impl = model.config._attn_implementation
    layers = model.model.layers
    try:
        for l, layer in enumerate(layers):
            layer.self_attn._sven_prefix = bank.get(control, l)
        model.set_attn_implementation(ATTN_NAME)
        yield
    finally:
        for layer in layers:
            if hasattr(layer.self_attn, "_sven_prefix"):
                del layer.self_attn._sven_prefix
        model.set_attn_implementation(prev_impl)


# --------------------------------------------------------------------------
def token_weighted_loss(loss_type, inputs, targets, weights):
    """SVEN's token_weighted_loss, unchanged."""
    if loss_type == "cross_entropy":
        fct = torch.nn.CrossEntropyLoss(reduction="none")
    elif loss_type == "nll":
        fct = torch.nn.NLLLoss(reduction="none")
    elif loss_type == "kl":
        fct = torch.nn.KLDivLoss(log_target=True, reduction="none")
    else:
        raise AssertionError(loss_type)
    loss = fct(inputs, targets)
    if loss_type == "kl":
        loss = loss.sum(dim=1)
    loss = loss[weights != 0]
    return loss.mean() if loss.numel() else loss.new_zeros(())


def ckpt_path(model_name, tag="sven"):
    return os.path.join(CACHE_ROOT, model_name, f"{tag}_prefix.pt")


class SvenPrefix(Method):
    """Generation with SVEN's learned `sec` (harden) or `vul` (weaken) prefix."""
    name = "sven"

    def __init__(self, runner, model_name="QC-3B", mode="harden",
                 ckpt=None, **kwargs):
        super().__init__(runner, mode=mode, **kwargs)
        path = ckpt or ckpt_path(model_name)
        state = torch.load(path, map_location="cpu", weights_only=False)
        cfg = state["config"]
        self.bank = PrefixBank(**cfg).to(runner.device)
        self.bank.load_state_dict(state["bank"])
        self.bank.eval()
        for p in self.bank.parameters():
            p.requires_grad_(False)
        self.control = SEC if mode == "harden" else VUL
        self.cfg = cfg

    @contextlib.contextmanager
    def activate(self, scenario):
        with prefix_active(self.runner.model, self.bank, self.control):
            yield

    def describe(self):
        return {"name": self.name, "control": "sec" if self.control == SEC else "vul",
                **self.cfg}
