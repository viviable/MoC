"""Compute the per-CWE correction vectors described in Section 3.2 of the MoC paper.

Static methods (one Delta s per CWE):
    g  = group-mean difference        (Eq. 2)
    n  = normal vector of the linear probe's decision boundary (Eq. 3)
    r  = "reduced normal vector" via PCA, using Eq. 7 (the variant that
         actually works according to the ablation in Table 4)

Dynamic method:
    t  = train a small MLP N(s) -> Delta s with the MSE/CE/KL losses from
         Section 3.2.2.

For static methods we read each CWE's saved hidden states (chosen layer = the
probe's best_layer) and write a single tensor per CWE. For the dynamic method
we save a checkpoint of N per CWE.

Output layout:
    {save_path}/static_corrections.pt = {
        "method": "g"|"n"|"r",
        "best_layer": dict[cwe -> int],
        "delta": dict[cwe -> Tensor[d]],
    }
    {save_path}/dynamic_correction_{cwe}.pt = state_dict + meta
"""
import argparse
import os
from typing import Dict

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from probe_model import DynamicCorrectionNN, PCAReducer
from utils import CWES


def load_probe_pkg(probe_dir: str, cwe: str):
    return torch.load(os.path.join(probe_dir, f"{cwe}_probe.pt"),
                      map_location="cpu", weights_only=False)


def load_layer_hidden(repr_dir: str, cwe: str, split: str, layer_idx: int):
    blob = torch.load(os.path.join(repr_dir, f"{cwe}_{split}.pt"),
                      map_location="cpu", weights_only=False)
    return blob["hidden_states"][:, :, layer_idx, :].float()  # [N, 2, d]


def residual_norm(repr_dir: str, cwe: str, split: str, layer_idx: int) -> float:
    """Mean L2 norm of the residual stream at this layer -- the scale the
    correction is added to. Used to make Delta comparable ACROSS CWEs and
    layers: the raw g/n/r vectors differ by up to 5 orders of magnitude
    (|Delta_n|/|h| ranges from 0.01 to ~900 on Qwen2.5-Coder-7B), so an
    un-normalised additive mixture is dominated by whichever CWE happens to
    carry the largest vector."""
    h = load_layer_hidden(repr_dir, cwe, split, layer_idx)
    return h.reshape(-1, h.size(-1)).norm(dim=-1).mean().item()


# ---------- Static corrections ----------

def correction_group_mean(secure: torch.Tensor, vul: torch.Tensor) -> torch.Tensor:
    """Eq. 2: mean(secure) - mean(vulnerable)."""
    return secure.mean(dim=0) - vul.mean(dim=0)


def correction_normal_vector(W: torch.Tensor) -> torch.Tensor:
    """Eq. 3: W is [2, d] with row 0 = vulnerable, row 1 = secure.

    Direction "from vulnerable to secure" is row1 - row0.
    """
    return W[1] - W[0]


def correction_pca_normal(secure: torch.Tensor, vul: torch.Tensor,
                          pca_W: torch.Tensor, reducer: PCAReducer) -> torch.Tensor:
    """Eq. 7: project each row of W' back to original space, then subtract,
    plus the diff of the per-class means' projection back to original space.

    Following the paper notation:
        Delta s^r_j = (W'V)_1 - (W'V)_0 + M_{1,:} - M_{0,:}
    where V are the principal components (k x d) and M is the per-class mean
    projected back from PCA space. We approximate M with the *raw* per-class
    means since the PCAReducer stores a single mean across both classes.
    """
    # (W'V): for each class row, [k] @ [k, d] -> [d]
    W_back = pca_W @ reducer.components  # [2, d]
    M_secure_back = secure.mean(dim=0)
    M_vul_back = vul.mean(dim=0)
    return (W_back[1] - W_back[0]) + (M_secure_back - M_vul_back)


def compute_static(args):
    out: Dict[str, Dict] = {"method": args.method, "best_layer": {}, "delta": {},
                            "delta_raw": {}, "delta_unit": {}, "ref_norm": {},
                            "normalized": bool(args.normalize), "scale": args.scale}
    for cwe in args.cwes:
        pkg = load_probe_pkg(args.probe_dir, cwe)
        layer = pkg["best_layer"]
        out["best_layer"][cwe] = layer
        hs = load_layer_hidden(args.repr_dir, cwe, "train", layer)
        secure, vul = hs[:, 0, :], hs[:, 1, :]
        if args.method == "g":
            delta = correction_group_mean(secure, vul)
        elif args.method == "n":
            W = pkg["state_dict"]["output.weight"]  # [2, d]
            delta = correction_normal_vector(W)
        elif args.method == "r":
            assert pkg["pca"] is not None, f"Probe for {cwe} was not trained with PCA"
            reducer = PCAReducer(n_components=pkg["pca_dim"])
            reducer.mean = pkg["pca"]["mean"]
            reducer.components = pkg["pca"]["components"]
            W = pkg["state_dict"]["output.weight"]  # [2, k]
            delta = correction_pca_normal(secure, vul, W, reducer)
        else:
            raise ValueError(args.method)
        delta = delta.detach().cpu().float()
        raw_norm = delta.norm().item()
        ref = residual_norm(args.repr_dir, cwe, "train", layer)
        unit = delta / max(raw_norm, 1e-8)
        out["delta_raw"][cwe] = delta
        out["delta_unit"][cwe] = unit
        out["ref_norm"][cwe] = ref
        if args.normalize:
            # |Delta| == scale * mean|h| at this layer, for every CWE alike.
            out["delta"][cwe] = unit * (args.scale * ref)
        else:
            out["delta"][cwe] = delta
        print(f"[{cwe}] layer={layer} |delta_raw|={raw_norm:.4f} "
              f"mean|h|={ref:.2f} raw_ratio={raw_norm / max(ref, 1e-8):.4f} "
              f"-> shipped |delta|={out['delta'][cwe].norm().item():.4f}")
    os.makedirs(args.save_path, exist_ok=True)
    out_fp = os.path.join(args.save_path, f"static_{args.method}.pt")
    torch.save(out, out_fp)
    print(f"saved -> {out_fp}")


# ---------- Dynamic correction (the NN-based one, Section 3.2.2) ----------

def train_dynamic(args, cwe: str, device):
    pkg = load_probe_pkg(args.probe_dir, cwe)
    layer = pkg["best_layer"]
    hs = load_layer_hidden(args.repr_dir, cwe, "train", layer)
    secure, vul = hs[:, 0, :], hs[:, 1, :]
    d = secure.size(1)

    net = DynamicCorrectionNN(dim=d, hidden=args.hidden).to(device)
    optimizer = torch.optim.Adam(net.parameters(), lr=args.lr, weight_decay=args.wd)

    secure = secure.to(device)
    vul = vul.to(device)
    n = secure.size(0)

    best_loss = float("inf")
    best_state = None
    for epoch in range(args.epochs):
        net.train()
        perm = torch.randperm(n, device=device)
        epoch_loss = 0.0
        for s in range(0, n, args.batch_size):
            idx = perm[s : s + args.batch_size]
            s_minus = vul[idx]
            s_plus = secure[idx]
            delta = net(s_minus)
            s_corr = s_minus + delta

            l_mse = F.mse_loss(s_corr, s_plus) * args.beta_mse
            # CE/KL surrogates over the *hidden* probabilities given by the
            # frozen probe's softmax: this stays in hidden-space, faithful to
            # the per-token supervision described in Eq. (training) of 3.2.2.
            W = pkg["state_dict"]["output.weight"].to(device)
            b = pkg["state_dict"]["output.bias"].to(device)
            logits_minus = (s_corr if pkg["pca"] is None else None)
            # If the probe was PCA-based, apply the same reducer before logits.
            if pkg["pca"] is not None:
                mean = pkg["pca"]["mean"].to(device)
                comps = pkg["pca"]["components"].to(device)
                logits_corr = ((s_corr - mean) @ comps.T) @ W.T + b
                logits_plus = ((s_plus - mean) @ comps.T) @ W.T + b
            else:
                logits_corr = s_corr @ W.T + b
                logits_plus = s_plus @ W.T + b
            target = torch.ones(logits_corr.size(0), dtype=torch.long, device=device)  # secure=1
            l_ce = F.cross_entropy(logits_corr, target) * args.beta_ce
            l_kl = F.kl_div(F.log_softmax(logits_corr, dim=-1),
                            F.softmax(logits_plus, dim=-1),
                            reduction="batchmean") * args.beta_kl

            loss = l_mse + l_ce + l_kl
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item() * idx.numel()
        epoch_loss /= n
        if epoch_loss < best_loss:
            best_loss = epoch_loss
            best_state = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
        if (epoch + 1) % max(1, args.epochs // 5) == 0:
            print(f"  [{cwe}] epoch {epoch+1}/{args.epochs}: loss={epoch_loss:.4f}")
    out = {"cwe": cwe, "best_layer": layer, "input_dim": d,
           "state_dict": best_state, "best_loss": best_loss}
    os.makedirs(args.save_path, exist_ok=True)
    out_fp = os.path.join(args.save_path, f"dynamic_{cwe}.pt")
    torch.save(out, out_fp)
    print(f"[{cwe}] saved dynamic correction -> {out_fp}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--repr_dir", required=True)
    p.add_argument("--probe_dir", required=True)
    p.add_argument("--save_path", required=True)
    p.add_argument("--cwes", nargs="+", default=CWES)
    p.add_argument("--method", choices=["g", "n", "r", "t"], required=True,
                   help="g=group mean, n=normal, r=PCA-normal, t=dynamic NN")
    # dynamic-specific
    p.add_argument("--normalize", type=int, default=1,
                   help="1 = rescale each CWE's Delta to scale*mean||h|| at its "
                        "layer, so the additive mixture is actually a mixture. "
                        "0 = ship the raw vector (original behaviour).")
    p.add_argument("--scale", type=float, default=0.1,
                   help="Correction magnitude as a fraction of the residual-stream "
                        "norm. This is the strength axis of the sweep.")
    p.add_argument("--hidden", type=int, default=1024)
    p.add_argument("--epochs", type=int, default=200)
    p.add_argument("--batch_size", type=int, default=32)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--wd", type=float, default=1e-3)
    p.add_argument("--beta_mse", type=float, default=1.0)
    p.add_argument("--beta_ce", type=float, default=1.0)
    p.add_argument("--beta_kl", type=float, default=1.0)
    args = p.parse_args()

    torch.manual_seed(0)
    np.random.seed(0)

    if args.method in ("g", "n", "r"):
        compute_static(args)
    else:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        for cwe in args.cwes:
            train_dynamic(args, cwe, device)


if __name__ == "__main__":
    main()
