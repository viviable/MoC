"""Per-CWE linear/MLP probe training over saved hidden states.

For each layer index in --layers (default: every --layer_stride-th layer over
the whole stack), we train one probe per CWE, then pick the layer with the best
internal-validation accuracy as L*. The on-disk val split is treated as a
held-out test set and is NEVER read here -- train_probe always carves its own
val out of the train split (--val_size) for early stopping and layer
selection, so val_acc/per_layer_acc reported below are not the same number as
test_probe will report.

Output for each CWE:
    {save_path}/{cwe}_probe.pt = {
        "cwe": cwe,
        "kind": "linear" | "linear_pca" | "mlp",
        "best_layer": int,
        "input_dim": int,
        "hidden_dim": int,
        "pca_dim": int (or 0),
        "state_dict": ...,
        "pca": {"mean": ..., "components": ...} (or None),
        "val_acc": float,
        "val_f1": float,
        "per_layer_acc": List[float],
    }
"""
import argparse
import os
from typing import List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split

from probe_model import build_probe, PCAReducer
from utils import CWES


def load_layer_data(repr_dir: str, cwe: str, split: str, layer_idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
    """Return X [N*2, d], y [N*2] with label 1=secure, 0=vulnerable."""
    blob = torch.load(os.path.join(repr_dir, f"{cwe}_{split}.pt"),
                      map_location="cpu", weights_only=False)
    hs = blob["hidden_states"][:, :, layer_idx, :].float()  # [N, 2, d]
    N = hs.size(0)
    secure = hs[:, 0, :]
    vul = hs[:, 1, :]
    X = torch.cat([secure, vul], dim=0)
    y = torch.cat([torch.ones(N, dtype=torch.long), torch.zeros(N, dtype=torch.long)], dim=0)
    return X, y


def run_layer(args, X_tr, y_tr, X_val, y_val, device) -> Tuple[nn.Module, float, float, PCAReducer, torch.Tensor, torch.Tensor]:
    input_dim = X_tr.size(1)
    reducer = None
    if args.kind == "linear_pca":
        reducer = PCAReducer(n_components=args.pca_dim).fit(X_tr)
        X_tr = reducer.transform(X_tr)
        X_val = reducer.transform(X_val)
        input_dim = args.pca_dim
        kind = "linear"
    else:
        kind = args.kind

    # Standardize per-feature; stats fit on train only.
    mu = X_tr.mean(dim=0)
    sigma = X_tr.std(dim=0).clamp_min(1e-6)
    X_tr = (X_tr - mu) / sigma
    X_val = (X_val - mu) / sigma

    probe = build_probe(kind, input_dim, hidden_size=args.hidden_size).to(device)
    if args.optimizer == "sgd":
        optimizer = optim.SGD(probe.parameters(), lr=args.lr, momentum=0.9, weight_decay=args.wd)
    else:
        optimizer = optim.Adam(probe.parameters(), lr=args.lr, weight_decay=args.wd)
    criterion = nn.CrossEntropyLoss()

    X_tr = X_tr.to(device)
    y_tr = y_tr.to(device)
    X_val = X_val.to(device)
    y_val_cpu = y_val.numpy()

    best_acc, best_f1, best_state = 0.0, 0.0, None
    n = X_tr.size(0)
    for epoch in range(args.epochs):
        probe.train()
        perm = torch.randperm(n, device=device)
        for s in range(0, n, args.batch_size):
            idx = perm[s : s + args.batch_size]
            logits = probe(X_tr[idx])
            loss = criterion(logits, y_tr[idx])
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        probe.eval()
        with torch.no_grad():
            preds = probe(X_val).argmax(dim=-1).cpu().numpy()
        acc = accuracy_score(y_val_cpu, preds)
        f1 = f1_score(y_val_cpu, preds, zero_division=0)
        if acc > best_acc:
            best_acc, best_f1 = acc, f1
            best_state = {k: v.detach().cpu().clone() for k, v in probe.state_dict().items()}
    probe.load_state_dict(best_state)
    return probe, best_acc, best_f1, reducer, mu, sigma


def train_one_cwe(args, cwe: str, device):
    blob = torch.load(os.path.join(args.repr_dir, f"{cwe}_train.pt"),
                      map_location="cpu", weights_only=False)
    n_layers = blob["hidden_states"].shape[2]
    if args.layers:
        layers = args.layers
    else:
        stride = max(1, args.layer_stride)
        layers = list(range(0, n_layers, stride))

    # Carve an internal val out of train (stratified, fixed seed) for early
    # stopping and layer picking. The on-disk val files are intentionally not
    # read here -- they are the held-out test set, evaluated by test_probe.
    per_layer_acc, per_layer_f1 = [], []
    best_pkg = None
    for layer in layers:
        X_full, y_full = load_layer_data(args.repr_dir, cwe, "train", layer)
        idx = np.arange(X_full.size(0))
        tr_idx, val_idx = train_test_split(
            idx, test_size=args.val_size, random_state=args.seed,
            stratify=y_full.numpy(),
        )
        X_tr, y_tr = X_full[tr_idx], y_full[tr_idx]
        X_val, y_val = X_full[val_idx], y_full[val_idx]

        probe, acc, f1, reducer, mu, sigma = run_layer(args, X_tr, y_tr, X_val, y_val, device)
        per_layer_acc.append(acc)
        per_layer_f1.append(f1)
        print(f"  [{cwe}] layer {layer}: acc={acc:.3f} f1={f1:.3f}")
        if best_pkg is None or acc > best_pkg["val_acc"]:
            # For the linear probe, fold the standardization (mu, sigma) directly
            # into W and b so the saved probe consumes raw hidden states. This
            # keeps the API stable for test_probe/corrections/moc_generate.
            #   logits = W @ ((x - mu) / sigma) + b
            #          = (W / sigma) @ x + (b - (W / sigma) @ mu)
            state_to_save = probe.state_dict()
            scaler_to_save = None
            if args.kind in ("linear", "linear_pca"):
                W = state_to_save["output.weight"]      # [2, in]
                b = state_to_save["output.bias"]        # [2]
                sigma_dev = sigma.to(W.device)
                mu_dev = mu.to(W.device)
                W_folded = W / sigma_dev.unsqueeze(0)
                b_folded = b - W_folded @ mu_dev
                state_to_save = dict(state_to_save)
                state_to_save["output.weight"] = W_folded
                state_to_save["output.bias"] = b_folded
            else:
                # MLP can't fold cleanly; downstream must apply scaler manually.
                scaler_to_save = {"mean": mu.cpu(), "std": sigma.cpu()}
            best_pkg = {
                "cwe": cwe,
                "kind": args.kind,
                "best_layer": layer,
                "input_dim": (args.pca_dim if args.kind == "linear_pca" else X_tr.size(1)),
                "hidden_dim": args.hidden_size,
                "pca_dim": args.pca_dim if args.kind == "linear_pca" else 0,
                "state_dict": state_to_save,
                "pca": ({"mean": reducer.mean, "components": reducer.components}
                        if reducer is not None else None),
                "scaler": scaler_to_save,
                "val_acc": acc,
                "val_f1": f1,
            }
    best_pkg["per_layer_acc"] = per_layer_acc
    best_pkg["per_layer_f1"] = per_layer_f1
    best_pkg["layers_searched"] = layers
    os.makedirs(args.save_path, exist_ok=True)
    out_fp = os.path.join(args.save_path, f"{cwe}_probe.pt")
    torch.save(best_pkg, out_fp)
    print(f"[{cwe}] best layer={best_pkg['best_layer']} acc={best_pkg['val_acc']:.3f} -> {out_fp}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--repr_dir", required=True)
    p.add_argument("--save_path", required=True)
    p.add_argument("--cwes", nargs="+", default=CWES)
    p.add_argument("--kind", choices=["linear", "linear_pca", "mlp"], default="linear")
    p.add_argument("--hidden_size", type=int, default=64,
                   help="MLP hidden size (only when --kind=mlp).")
    p.add_argument("--pca_dim", type=int, default=64,
                   help="PCA target dim (only when --kind=linear_pca).")
    p.add_argument("--layers", type=int, nargs="*", default=None,
                   help="If unset, search layers strided by --layer_stride over the whole "
                        "stack. Use negative idx to count from end.")
    p.add_argument("--layer_stride", type=int, default=1,
                   help="Stride used to enumerate layers when --layers is unset. "
                        "Set to 2 to search every other layer.")
    p.add_argument("--val_size", type=float, default=0.2,
                   help="Fraction of the train split held out (stratified) as the "
                        "internal val set for early stopping and layer selection. "
                        "The on-disk val files are never read here.")
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--batch_size", type=int, default=64)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--wd", type=float, default=1e-4)
    p.add_argument("--optimizer", choices=["sgd", "adam"], default="adam")
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    for cwe in args.cwes:
        train_one_cwe(args, cwe, device)


if __name__ == "__main__":
    main()
