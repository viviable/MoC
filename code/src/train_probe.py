"""Per-CWE linear/MLP probe training over saved hidden states.

Splitting is PAIR-GROUPED: SVEN's `func_src_before` / `func_src_after` are the
same function differing by a few lines, so their representations are nearly
identical. A row-level split puts one version of a function in train and the
other in val, which lets the probe memorise function identity and then answer
with the *wrong* label on its twin -- producing systematically BELOW-chance
validation accuracy. We therefore split on the function index: both versions of
a function always land on the same side.

For each layer index in --layers (default: every --layer_stride-th layer over
the whole stack) we run grouped K-fold CV and record mean/std accuracy, then
pick the layer with the best mean CV accuracy as L*. The final probe for L* is
refit on all of train. The on-disk val split is NEVER read here -- it is the
held-out test set, evaluated by test_probe.

Output for each CWE:
    {save_path}/{cwe}_probe.pt = {
        "cwe", "kind", "best_layer", "input_dim", "hidden_dim", "pca_dim",
        "state_dict", "pca", "scaler",
        "val_acc", "val_acc_std", "val_f1",      # grouped-CV at L*
        "per_layer_acc", "per_layer_acc_std", "per_layer_f1",
        "layers_searched", "n_pairs", "n_folds",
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
from sklearn.model_selection import KFold

from probe_model import build_probe, PCAReducer
from utils import CWES


def load_layer_data(repr_dir: str, cwe: str, split: str, layer_idx: int):
    """Return X [2N, d], y [2N] (1=secure, 0=vulnerable), groups [2N] = function id."""
    blob = torch.load(os.path.join(repr_dir, f"{cwe}_{split}.pt"),
                      map_location="cpu", weights_only=False)
    hs = blob["hidden_states"][:, :, layer_idx, :].float()  # [N, 2, d]
    N = hs.size(0)
    X = torch.cat([hs[:, 0, :], hs[:, 1, :]], dim=0)
    y = torch.cat([torch.ones(N, dtype=torch.long), torch.zeros(N, dtype=torch.long)], dim=0)
    groups = torch.cat([torch.arange(N), torch.arange(N)], dim=0)
    return X, y, groups


def fit_probe(args, X_tr, y_tr, X_va, y_va, device):
    """Train one probe. Returns (probe, acc, f1, reducer, mu, sigma)."""
    input_dim = X_tr.size(1)
    reducer = None
    if args.kind == "linear_pca":
        reducer = PCAReducer(n_components=args.pca_dim).fit(X_tr)
        X_tr = reducer.transform(X_tr)
        X_va = reducer.transform(X_va)
        input_dim = args.pca_dim
        kind = "linear"
    else:
        kind = args.kind

    mu = X_tr.mean(dim=0)
    sigma = X_tr.std(dim=0).clamp_min(1e-6)
    X_tr = (X_tr - mu) / sigma
    X_va = (X_va - mu) / sigma

    probe = build_probe(kind, input_dim, hidden_size=args.hidden_size).to(device)
    if args.optimizer == "sgd":
        opt = optim.SGD(probe.parameters(), lr=args.lr, momentum=0.9, weight_decay=args.wd)
    else:
        opt = optim.Adam(probe.parameters(), lr=args.lr, weight_decay=args.wd)
    crit = nn.CrossEntropyLoss()

    X_tr, y_tr = X_tr.to(device), y_tr.to(device)
    X_va = X_va.to(device)
    y_va_np = y_va.numpy()

    n = X_tr.size(0)
    for _ in range(args.epochs):
        probe.train()
        perm = torch.randperm(n, device=device)
        for s in range(0, n, args.batch_size):
            idx = perm[s: s + args.batch_size]
            loss = crit(probe(X_tr[idx]), y_tr[idx])
            opt.zero_grad()
            loss.backward()
            opt.step()
    # Report the END-of-training probe. Selecting the best epoch on the same
    # split we report would leak the fold's labels into the reported number.
    probe.eval()
    with torch.no_grad():
        preds = probe(X_va).argmax(dim=-1).cpu().numpy()
    acc = accuracy_score(y_va_np, preds)
    f1 = f1_score(y_va_np, preds, zero_division=0)
    return probe, acc, f1, reducer, mu, sigma


def fold_indices(N: int, n_folds: int, seed: int):
    """Grouped folds over FUNCTION index; both versions follow the function."""
    kf = KFold(n_splits=n_folds, shuffle=True, random_state=seed)
    for f_tr, f_va in kf.split(np.arange(N)):
        tr = np.concatenate([f_tr, f_tr + N])
        va = np.concatenate([f_va, f_va + N])
        yield tr, va


def train_one_cwe(args, cwe: str, device):
    blob = torch.load(os.path.join(args.repr_dir, f"{cwe}_train.pt"),
                      map_location="cpu", weights_only=False)
    n_layers = blob["hidden_states"].shape[2]
    N = blob["hidden_states"].shape[0]
    layers = args.layers if args.layers else list(range(0, n_layers, max(1, args.layer_stride)))
    n_folds = min(args.n_folds, N)

    accs_mean, accs_std, f1s = [], [], []
    for layer in layers:
        X, y, _ = load_layer_data(args.repr_dir, cwe, "train", layer)
        fa, ff = [], []
        for tr, va in fold_indices(N, n_folds, args.seed):
            _, a, f, _, _, _ = fit_probe(args, X[tr], y[tr], X[va], y[va], device)
            fa.append(a)
            ff.append(f)
        accs_mean.append(float(np.mean(fa)))
        accs_std.append(float(np.std(fa)))
        f1s.append(float(np.mean(ff)))
        print(f"  [{cwe}] layer {layer:>2}: acc={accs_mean[-1]:.3f}+-{accs_std[-1]:.3f} f1={f1s[-1]:.3f}")

    b = int(np.argmax(accs_mean))
    best_layer = layers[b]

    # Refit on ALL of train at the chosen layer -- this is the shipped probe.
    X, y, _ = load_layer_data(args.repr_dir, cwe, "train", best_layer)
    probe, _, _, reducer, mu, sigma = fit_probe(args, X, y, X[:2], y[:2], device)

    state = dict(probe.state_dict())
    scaler = None
    if args.kind in ("linear", "linear_pca"):
        # Fold standardisation into W, b so downstream consumes raw hidden states:
        #   W((x-mu)/sigma) + b = (W/sigma)x + (b - (W/sigma)mu)
        W = state["output.weight"]
        bb = state["output.bias"]
        Wf = W / sigma.to(W.device).unsqueeze(0)
        state["output.weight"] = Wf
        state["output.bias"] = bb - Wf @ mu.to(W.device)
    else:
        scaler = {"mean": mu.cpu(), "std": sigma.cpu()}

    pkg = {
        "cwe": cwe, "kind": args.kind, "best_layer": best_layer,
        "input_dim": (args.pca_dim if args.kind == "linear_pca" else X.size(1)),
        "hidden_dim": args.hidden_size,
        "pca_dim": args.pca_dim if args.kind == "linear_pca" else 0,
        "state_dict": state,
        "pca": ({"mean": reducer.mean, "components": reducer.components}
                if reducer is not None else None),
        "scaler": scaler,
        "val_acc": accs_mean[b], "val_acc_std": accs_std[b], "val_f1": f1s[b],
        "per_layer_acc": accs_mean, "per_layer_acc_std": accs_std,
        "per_layer_f1": f1s, "layers_searched": layers,
        "n_pairs": N, "n_folds": n_folds,
    }
    os.makedirs(args.save_path, exist_ok=True)
    fp = os.path.join(args.save_path, f"{cwe}_probe.pt")
    torch.save(pkg, fp)
    print(f"[{cwe}] best layer={best_layer} cv_acc={accs_mean[b]:.3f}+-{accs_std[b]:.3f} "
          f"(N={N} pairs, {n_folds}-fold grouped) -> {fp}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--repr_dir", required=True)
    p.add_argument("--save_path", required=True)
    p.add_argument("--cwes", nargs="+", default=CWES)
    p.add_argument("--kind", choices=["linear", "linear_pca", "mlp"], default="linear")
    p.add_argument("--hidden_size", type=int, default=64)
    p.add_argument("--pca_dim", type=int, default=64)
    p.add_argument("--layers", type=int, nargs="*", default=None)
    p.add_argument("--layer_stride", type=int, default=1)
    p.add_argument("--n_folds", type=int, default=5,
                   help="Grouped K-fold over function index (both versions of a "
                        "function always stay on the same side).")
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
