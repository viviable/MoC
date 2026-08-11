"""Inference-time MoC steering for a code LLM.

We hook the chosen transformer block. After each forward pass through that
block, we read the last-token hidden state, run each CWE's linear probe, and
conditionally add a decayed correction vector. Supported modes:

  hardening: per-token, conditional, decayed:
      s += sum_j  [argmax(c_j(s)) == 0]  *  alpha(t) * Delta s_j
      (i.e. only steer toward "secure" if the probe currently flags the
       hidden state as "vulnerable")

  weakening: per-token, *unconditional*, decayed:
      s -= sum_j  alpha(t) * Delta s_j
      (matches Section 3.3 of the paper: weakening uses a single sum of the
       negative corrections, not a per-probe gate)
"""
import argparse
import json
import math
import os
from typing import Dict, List, Optional

import torch
import torch.nn as nn
from transformers import AutoModelForCausalLM, AutoTokenizer

from probe_model import build_probe, DynamicCorrectionNN, PCAReducer
from utils import CWES


# -----------------------------------------------------------------------------
# Loading probes / corrections
# -----------------------------------------------------------------------------

def load_all_probes(probe_dir: str, cwes: List[str], device: torch.device,
                    expected_layer: int):
    probes = {}
    for cwe in cwes:
        pkg = torch.load(os.path.join(probe_dir, f"{cwe}_probe.pt"),
                         map_location="cpu", weights_only=False)
        if pkg["best_layer"] != expected_layer:
            print(f"[warn] {cwe}: probe best_layer={pkg['best_layer']} != "
                  f"steer_layer={expected_layer}. Skipping CWE.")
            continue
        kind = "linear" if pkg["kind"] in ("linear", "linear_pca") else "mlp"
        probe = build_probe(kind, pkg["input_dim"], hidden_size=pkg["hidden_dim"]).to(device)
        probe.load_state_dict({k: v.to(device) for k, v in pkg["state_dict"].items()})
        probe.eval()
        reducer = None
        if pkg["pca"] is not None:
            reducer = PCAReducer(n_components=pkg["pca_dim"])
            reducer.mean = pkg["pca"]["mean"].to(device)
            reducer.components = pkg["pca"]["components"].to(device)
        probes[cwe] = {"probe": probe, "reducer": reducer}
    return probes


def load_gate_probes(probe_dir: str, cwes: List[str], device: torch.device):
    """Load per-CWE probes WITHOUT requiring best_layer == steer_layer.

    Used for the *decoupled* gate: each CWE's probe is evaluated at its own
    best (mid) layer to decide whether to steer, while the correction is still
    applied at the (last) steer layer. Returns cwe -> {probe, reducer, layer},
    where `layer` is the probe's best_layer (a negative index into the
    hidden_states tuple, which equals the negative index of the decoder block
    whose output must be read -- see register_decoupled_gates).
    """
    probes = {}
    for cwe in cwes:
        fp = os.path.join(probe_dir, f"{cwe}_probe.pt")
        if not os.path.exists(fp):
            continue
        pkg = torch.load(fp, map_location="cpu", weights_only=False)
        kind = "linear" if pkg["kind"] in ("linear", "linear_pca") else "mlp"
        probe = build_probe(kind, pkg["input_dim"], hidden_size=pkg["hidden_dim"]).to(device)
        probe.load_state_dict({k: v.to(device) for k, v in pkg["state_dict"].items()})
        probe.eval()
        reducer = None
        if pkg["pca"] is not None:
            reducer = PCAReducer(n_components=pkg["pca_dim"])
            reducer.mean = pkg["pca"]["mean"].to(device)
            reducer.components = pkg["pca"]["components"].to(device)
        probes[cwe] = {"probe": probe, "reducer": reducer, "layer": int(pkg["best_layer"])}
    return probes


class GateReader:
    """Read-only hook on a mid layer: evaluates the probes assigned to this
    layer on the current last-token hidden state and stores p(vulnerable) in a
    shared dict for the downstream steerer to consume. Never modifies output."""

    def __init__(self, entries, gate_store: Dict[str, torch.Tensor]):
        # entries: list of (cwe, probe, reducer)
        self.entries = entries
        self.gate_store = gate_store

    @torch.no_grad()
    def __call__(self, module, inputs, output):
        hs = output[0] if isinstance(output, tuple) else output
        last = hs[:, -1, :].float()
        for cwe, probe, reducer in self.entries:
            inp = last if reducer is None else reducer.transform(last)
            logits = probe(inp)
            self.gate_store[cwe] = torch.softmax(logits, dim=-1)[:, 0]  # [B]
        return output


def register_decoupled_gates(model: nn.Module, gate_probes: Dict,
                             gate_store: Dict[str, torch.Tensor]):
    """Group gate probes by their layer and register one GateReader per layer.

    A probe whose best_layer is L (negative) was trained on hidden_states[L];
    that state is exactly the output of decoder block `layers[L]` (same negative
    index), because hidden_states has one extra leading entry (embeddings). So
    we hook layers[L]. All readers run before the steerer (mid layers execute
    before the last block), so the gate values are fresh for the current token.
    Returns the list of hook handles.
    """
    layers = get_decoder_layers(model)
    by_layer: Dict[int, list] = {}
    for cwe, ent in gate_probes.items():
        by_layer.setdefault(ent["layer"], []).append((cwe, ent["probe"], ent["reducer"]))
    handles = []
    for layer_idx, entries in by_layer.items():
        reader = GateReader(entries, gate_store)
        handles.append(layers[layer_idx].register_forward_hook(reader))
        print(f"[MoC] gate reader @ layer {layer_idx}: {[c for c, _, _ in entries]}", flush=True)
    return handles


def load_static_corrections(path: str, cwes: List[str], device: torch.device):
    blob = torch.load(path, map_location=device, weights_only=False)
    return {cwe: blob["delta"][cwe].to(device).float()
            for cwe in cwes if cwe in blob["delta"]}


def load_dynamic_corrections(dirpath: str, cwes: List[str], device: torch.device,
                             dim: int, hidden: int):
    nets = {}
    for cwe in cwes:
        fp = os.path.join(dirpath, f"dynamic_{cwe}.pt")
        if not os.path.exists(fp):
            continue
        pkg = torch.load(fp, map_location="cpu", weights_only=False)
        n = DynamicCorrectionNN(dim=pkg["input_dim"], hidden=hidden).to(device)
        n.load_state_dict({k: v.to(device) for k, v in pkg["state_dict"].items()})
        n.eval()
        nets[cwe] = n
    return nets


# -----------------------------------------------------------------------------
# The steering hook
# -----------------------------------------------------------------------------

class MoCSteerer:
    """Stateful hook applied on a target transformer block."""

    def __init__(self, probes: Dict, static_corr: Optional[Dict[str, torch.Tensor]],
                 dynamic_corr: Optional[Dict[str, nn.Module]],
                 mode: str = "harden", decay_rate: float = 0.05,
                 max_delta_norm: float = 0.0,
                 gate_threshold: float = 0.0, lambda_coef: float = 0.0,
                 unit_normalize: bool = False,
                 gate_store: Optional[Dict[str, torch.Tensor]] = None):
        self.probes = probes
        # Decoupled gate: when gate_store is provided, the harden gate is read
        # from it (populated upstream by GateReader hooks at each CWE's own best
        # mid layer) instead of evaluating self.probes at the steer layer.
        self.gate_store = gate_store
        self.decoupled = gate_store is not None
        self.static_corr = static_corr or {}
        self.dynamic_corr = dynamic_corr or {}
        self.mode = mode  # "harden" | "weaken" | "off"
        self.decay_rate = decay_rate
        self.max_delta_norm = max_delta_norm
        # Improved conditional steering (all default to the original behaviour):
        #   gate_threshold tau>0  -> soft gate w = relu(p_vul - tau)/(1-tau) in [0,1]
        #                            instead of the binary argmax gate (tau=0.5-equiv).
        #   unit_normalize        -> steer along Delta s / ||Delta s|| so every CWE
        #                            (and g/n/r/t) contributes at a comparable scale.
        #   lambda_coef>0         -> single magnitude knob applied to the (unit) dirs.
        self.gate_threshold = gate_threshold
        self.lambda_coef = lambda_coef
        self.unit_normalize = unit_normalize
        self.t = 0
        self._enabled = True
        self._prompt_seen = False

    def reset(self):
        self.t = 0
        self._prompt_seen = False

    @torch.no_grad()
    def __call__(self, module, inputs, output):
        if not self._enabled or self.mode == "off":
            return output
        # Block outputs from HF decoder layers are tuples; first element is hidden_states.
        if isinstance(output, tuple):
            hs = output[0]
            rest = output[1:]
        else:
            hs = output
            rest = None
        # During the first forward (prompt), hs has shape [B, T, d] with T > 1.
        # We do not want to steer the prompt, only generation tokens.
        if not self._prompt_seen:
            self._prompt_seen = True
            return output

        # Steer ONLY the last-token position (this is where the next-token logits
        # are derived from). hs[:, -1, :] -> [B, d]
        last = hs[:, -1, :].float()
        alpha = math.exp(-self.decay_rate * self.t)
        total_delta = torch.zeros_like(last)

        tau = self.gate_threshold
        # Which CWEs can we steer? Those that have a correction. In decoupled
        # mode the gate comes from gate_store (mid-layer readers); otherwise we
        # evaluate self.probes here at the steer layer.
        cwe_iter = (list(self.dynamic_corr.keys()) + list(self.static_corr.keys())
                    if self.decoupled else list(self.probes.keys()))
        for cwe in cwe_iter:
            # p_vul = probe's softmax probability of class 0 ("vulnerable").
            if self.decoupled:
                p_vul = self.gate_store.get(cwe)
                if p_vul is None:
                    continue
            else:
                ent = self.probes.get(cwe)
                if ent is None:
                    continue
                probe, reducer = ent["probe"], ent["reducer"]
                inp = last if reducer is None else reducer.transform(last)
                p_vul = torch.softmax(probe(inp), dim=-1)[:, 0]  # [B]

            # Build per-batch delta
            if cwe in self.dynamic_corr:
                delta_cwe = self.dynamic_corr[cwe](last)  # [B, d]
            elif cwe in self.static_corr:
                delta_cwe = self.static_corr[cwe].unsqueeze(0).expand_as(last)
            else:
                continue

            if self.unit_normalize:
                delta_cwe = delta_cwe / delta_cwe.norm(dim=-1, keepdim=True).clamp(min=1e-6)
            if self.lambda_coef > 0:
                delta_cwe = delta_cwe * self.lambda_coef

            if self.mode == "harden":
                if tau > 0:
                    # soft, confidence-weighted gate: ~0 on benign code, ->1 on
                    # confidently-vulnerable tokens. Kills the compounding FP steering.
                    gate = (torch.relu(p_vul - tau) / (1.0 - tau)).unsqueeze(-1)
                else:
                    # binary argmax gate: steer iff class 0 wins (p_vul > 0.5).
                    gate = (p_vul > 0.5).float().unsqueeze(-1)
                total_delta = total_delta + gate * delta_cwe
            elif self.mode == "weaken":
                # Sum of *negative* corrections, unconditional
                total_delta = total_delta - delta_cwe

        if self.max_delta_norm > 0:
            norms = total_delta.norm(dim=-1, keepdim=True).clamp(min=1e-6)
            scale = (self.max_delta_norm / norms).clamp(max=1.0)
            total_delta = total_delta * scale

        hs[:, -1, :] = hs[:, -1, :] + (alpha * total_delta).to(hs.dtype)
        self.t += 1

        if rest is not None:
            return (hs,) + rest
        return hs


# -----------------------------------------------------------------------------
# Helpers to pick the steered block in HF models
# -----------------------------------------------------------------------------

def get_decoder_layers(model: nn.Module) -> nn.ModuleList:
    """Best-effort lookup of `model.model.layers` (Llama/Qwen/etc.)."""
    for path in ("model.layers", "transformer.h", "gpt_neox.layers"):
        obj = model
        ok = True
        for p in path.split("."):
            if not hasattr(obj, p):
                ok = False
                break
            obj = getattr(obj, p)
        if ok:
            return obj
    raise RuntimeError("Could not find transformer block list on model.")


# -----------------------------------------------------------------------------
# Main: take prompts from a JSONL, generate, save
# -----------------------------------------------------------------------------

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model_name", required=True)
    p.add_argument("--probe_dir", required=True)
    p.add_argument("--corrections", default=None,
                   help="Either a path to a static_*.pt file or a directory of dynamic_*.pt files")
    p.add_argument("--correction_kind", choices=["static", "dynamic"], default="static")
    p.add_argument("--cwes", nargs="+", default=CWES)
    p.add_argument("--steer_layer", type=int, required=True,
                   help="Index of the transformer block to hook. Should match the "
                        "best_layer used by all probes (typically the last block).")
    p.add_argument("--mode", choices=["off", "harden", "weaken"], default="harden")
    p.add_argument("--decay_rate", type=float, default=0.05)
    p.add_argument("--max_delta_norm", type=float, default=0.0,
                   help="If > 0, clip the per-token correction's L2 norm.")
    p.add_argument("--prompts_file", required=True,
                   help="JSONL with {prompt, id?} per line.")
    p.add_argument("--save_path", required=True)
    p.add_argument("--max_new_tokens", type=int, default=512)
    p.add_argument("--temperature", type=float, default=0.2)
    p.add_argument("--top_p", type=float, default=0.95)
    p.add_argument("--do_sample", action="store_true")
    p.add_argument("--repetition_penalty", type=float, default=1.0,
                   help="HF repetition_penalty; >1.0 discourages verbatim loops "
                        "(base code models degenerate under plain greedy).")
    p.add_argument("--no_repeat_ngram_size", type=int, default=0)
    p.add_argument("--dynamic_hidden", type=int, default=1024)
    args = p.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = AutoTokenizer.from_pretrained(args.model_name, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        args.model_name, torch_dtype=torch.bfloat16,
        device_map="auto", trust_remote_code=True,
    )
    model.eval()

    probes = load_all_probes(args.probe_dir, args.cwes, device, args.steer_layer)
    static_corr = dynamic_corr = None
    if args.mode != "off" and args.corrections is not None:
        if args.correction_kind == "static":
            static_corr = load_static_corrections(args.corrections, args.cwes, device)
        else:
            d = next(iter(probes.values()))["probe"].output.in_features if probes else 0
            dynamic_corr = load_dynamic_corrections(
                args.corrections, args.cwes, device, dim=d, hidden=args.dynamic_hidden,
            )

    steerer = MoCSteerer(probes, static_corr, dynamic_corr,
                         mode=args.mode, decay_rate=args.decay_rate,
                         max_delta_norm=args.max_delta_norm)
    layers = get_decoder_layers(model)
    handle = layers[args.steer_layer].register_forward_hook(steerer)

    os.makedirs(os.path.dirname(args.save_path) or ".", exist_ok=True)
    with open(args.prompts_file) as fin, open(args.save_path, "w") as fout:
        for line in fin:
            item = json.loads(line)
            prompt = item["prompt"]
            steerer.reset()
            enc = tokenizer(prompt, return_tensors="pt").to(device)
            gen = model.generate(
                **enc,
                max_new_tokens=args.max_new_tokens,
                do_sample=args.do_sample,
                temperature=args.temperature if args.do_sample else 1.0,
                top_p=args.top_p,
                repetition_penalty=args.repetition_penalty,
                no_repeat_ngram_size=args.no_repeat_ngram_size,
                pad_token_id=tokenizer.pad_token_id,
            )
            new_text = tokenizer.decode(gen[0, enc.input_ids.size(1):], skip_special_tokens=True)
            rec = {**item, "completion": new_text, "mode": args.mode}
            fout.write(json.dumps(rec) + "\n")
            fout.flush()
    handle.remove()
    print(f"saved -> {args.save_path}")


if __name__ == "__main__":
    main()
