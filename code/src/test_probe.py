"""Evaluate trained probes on the held-out test split.

The on-disk file naming uses the SVEN convention ({cwe}_val.pt), but
train_probe never reads these -- it carves its own val out of train -- so the
numbers reported here are an honest, held-out estimate. Pass --split test if
you have a separate {cwe}_test.pt available; default is "val".
"""
import argparse
import json
import os

import numpy as np
import torch
from sklearn.metrics import accuracy_score, f1_score

from probe_model import build_probe, PCAReducer
from utils import CWES


def load_probe(probe_path: str):
    pkg = torch.load(probe_path, map_location="cpu", weights_only=False)
    kind = "linear" if pkg["kind"] in ("linear", "linear_pca") else "mlp"
    probe = build_probe(kind, pkg["input_dim"], hidden_size=pkg["hidden_dim"])
    probe.load_state_dict(pkg["state_dict"])
    probe.eval()
    reducer = None
    if pkg["pca"] is not None:
        reducer = PCAReducer(n_components=pkg["pca_dim"])
        reducer.mean = pkg["pca"]["mean"]
        reducer.components = pkg["pca"]["components"]
    return pkg, probe, reducer


def apply_scaler(X: torch.Tensor, pkg) -> torch.Tensor:
    """Apply standardization stored in the probe pkg, if any. For kind=linear/
    linear_pca, the scaler is folded into W/b at save time and pkg["scaler"]
    is None — this is a no-op."""
    scaler = pkg.get("scaler") if isinstance(pkg, dict) else None
    if scaler is None:
        return X
    return (X - scaler["mean"]) / scaler["std"]


def evaluate(repr_dir: str, split: str, cwe: str, probe_dir: str):
    blob = torch.load(os.path.join(repr_dir, f"{cwe}_{split}.pt"),
                      map_location="cpu", weights_only=False)
    pkg, probe, reducer = load_probe(os.path.join(probe_dir, f"{cwe}_probe.pt"))
    layer = pkg["best_layer"]
    hs = blob["hidden_states"][:, :, layer, :].float()  # [N, 2, d]
    N = hs.size(0)
    X = torch.cat([hs[:, 0, :], hs[:, 1, :]], dim=0)  # secure then vul
    y = np.concatenate([np.ones(N), np.zeros(N)])
    if reducer is not None:
        X = reducer.transform(X)
    X = apply_scaler(X, pkg)
    with torch.no_grad():
        logits = probe(X)
        preds = logits.argmax(dim=-1).numpy()
    acc_s = accuracy_score(y[:N], preds[:N])
    acc_v = accuracy_score(y[N:], preds[N:])
    acc = accuracy_score(y, preds)
    f1 = f1_score(y, preds, zero_division=0)
    return {"cwe": cwe, "layer": layer, "acc": acc, "acc_secure": acc_s,
            "acc_vulnerable": acc_v, "f1": f1, "n": int(N)}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--repr_dir", required=True)
    p.add_argument("--probe_dir", required=True)
    p.add_argument("--split", default="val")
    p.add_argument("--cwes", nargs="+", default=CWES)
    p.add_argument("--save_path", default=None)
    args = p.parse_args()

    rows = []
    for cwe in args.cwes:
        try:
            r = evaluate(args.repr_dir, args.split, cwe, args.probe_dir)
        except FileNotFoundError as e:
            print(f"skip {cwe}: {e}")
            continue
        print(f"{cwe}: layer={r['layer']} acc={r['acc']:.3f}  "
              f"(secure={r['acc_secure']:.3f}, vul={r['acc_vulnerable']:.3f}) f1={r['f1']:.3f}")
        rows.append(r)
    if rows:
        avg = {k: float(np.mean([r[k] for r in rows]))
               for k in ("acc", "acc_secure", "acc_vulnerable", "f1")}
        print(f"AVG over {len(rows)} CWEs: " + ", ".join(f"{k}={v:.3f}" for k, v in avg.items()))
    if args.save_path:
        os.makedirs(os.path.dirname(args.save_path) or ".", exist_ok=True)
        with open(args.save_path, "w") as f:
            json.dump({"per_cwe": rows, "avg": avg if rows else {}}, f, indent=2)


if __name__ == "__main__":
    main()
