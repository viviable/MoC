"""Controls for the central claim: are injection CWEs linearly decodable while
memory CWEs are not?

E1 nonlinear    MLP probe -- distinguishes "not represented" from "not LINEARLY
                represented". If memory CWEs stay at chance under an MLP too,
                the stronger claim holds.
E2 null         labels shuffled within the CWE. Must land on 0.50; anything
                above it means residual leakage survives the grouped split.
E3 size control injection CWEs subsampled to the smallest memory-family N, to
                kill the "memory CWEs just have less data" objection.
E4 heldout      accuracy on the on-disk val split (never touched in training).
"""
import argparse, json, os, sys
import numpy as np, torch
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.model_selection import KFold

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from utils import CWES

FAM = {"cwe-022": "injection", "cwe-078": "injection", "cwe-079": "injection",
       "cwe-089": "injection", "cwe-125": "memory", "cwe-476": "memory",
       "cwe-787": "memory", "cwe-416": "memory", "cwe-190": "arithmetic"}
READOUTS = ["last", "code_mean", "code_max", "span_mean"]


def mk(kind, seed):
    if kind == "linear":
        return LogisticRegression(max_iter=2000, C=1.0)
    return MLPClassifier(hidden_layer_sizes=(64,), max_iter=1500,
                         early_stopping=False, random_state=seed, alpha=1e-2)


def grouped_cv(X, y, N, kind="linear", folds=5, seed=0, sub=None, shuffle=False):
    rng = np.random.default_rng(seed)
    idx = np.arange(N)
    if sub is not None and sub < N:
        idx = rng.choice(N, size=sub, replace=False)
    n = len(idx)
    yy = y.copy()
    if shuffle:                       # permute labels at the FUNCTION level
        perm = rng.permutation(n)
        lab = np.concatenate([np.ones(n), np.zeros(n)]).astype(int)
        lab = np.concatenate([lab[:n][perm], lab[n:][perm]])
    kf = KFold(n_splits=min(folds, n), shuffle=True, random_state=seed)
    acc = []
    for a, b in kf.split(np.arange(n)):
        tr = np.concatenate([idx[a], idx[a] + N]); va = np.concatenate([idx[b], idx[b] + N])
        ytr, yva = yy[tr], yy[va]
        if shuffle:
            ytr = rng.permutation(ytr)
        m = mk(kind, seed).fit(X[tr], ytr)
        acc.append(m.score(X[va], yva))
    return float(np.mean(acc)), float(np.std(acc))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    ap.add_argument("--root", default=os.path.join(os.path.dirname(__file__), ".."))
    ap.add_argument("--stride", type=int, default=8)
    a = ap.parse_args()
    rd = f"{a.root}/representations_pool/{a.tag}"
    pj = f"{a.root}/analysis/pool_{a.tag}.json"
    base = json.load(open(pj)) if os.path.exists(pj) else None
    cwes = [c for c in CWES if os.path.exists(f"{rd}/{c}_train.pt")]
    if not cwes:
        sys.exit(f"no cached representations under {rd}")
    R = {"tag": a.tag, "cwes": cwes, "family": {c: FAM[c] for c in cwes}, "exp": {}}
    Ns = {c: torch.load(f"{rd}/{c}_train.pt", map_location="cpu",
                        weights_only=False)["hidden_states"].shape[0] for c in cwes}
    sub_n = min(Ns[c] for c in cwes if FAM[c] == "memory")
    R["subsample_n"] = int(sub_n)
    print(f"[{a.tag}] subsample N = {sub_n} (smallest memory-family CWE)")

    for c in cwes:
        b = torch.load(f"{rd}/{c}_train.pt", map_location="cpu", weights_only=False)
        hs = b["hidden_states"]; names = b["readouts"]
        N, _, P, L, d = hs.shape
        vfp = f"{rd}/{c}_val.pt"
        vb = torch.load(vfp, map_location="cpu", weights_only=False) if os.path.exists(vfp) else None
        R["exp"][c] = {}
        for nm in READOUTS:
            pi = names.index(nm)
            # pick the layer the linear sweep already found best, else mid-stack
            if base and c in base.get("grid", {}) and nm in base["grid"][c]:
                Lb = max(base["grid"][c][nm], key=lambda z: z["acc"])["layer"]
            else:
                Lb = L // 2
            X = torch.cat([hs[:, 0, pi, Lb, :], hs[:, 1, pi, Lb, :]]).float().numpy()
            y = np.concatenate([np.ones(N), np.zeros(N)]).astype(int)
            e = {"layer": int(Lb), "N": int(N)}
            e["linear"], e["linear_sd"] = grouped_cv(X, y, N, "linear")
            e["null"], e["null_sd"] = grouped_cv(X, y, N, "linear", shuffle=True)
            e["sub"], e["sub_sd"] = grouped_cv(X, y, N, "linear", sub=sub_n)
            # MLP over a coarse layer sweep (nonlinear probes prefer other depths)
            best = (-1, None)
            for l in range(0, L, a.stride):
                Xl = torch.cat([hs[:, 0, pi, l, :], hs[:, 1, pi, l, :]]).float().numpy()
                m, s = grouped_cv(Xl, y, N, "mlp")
                if m > best[0]:
                    best = (m, {"acc": m, "sd": s, "layer": int(l)})
            e["mlp"] = best[1]
            if vb is not None:
                vh = vb["hidden_states"]; Nv = vh.shape[0]
                Xv = torch.cat([vh[:, 0, pi, Lb, :], vh[:, 1, pi, Lb, :]]).float().numpy()
                yv = np.concatenate([np.ones(Nv), np.zeros(Nv)]).astype(int)
                clf = mk("linear", 0).fit(X, y)
                e["heldout"] = float(clf.score(Xv, yv)); e["heldout_n"] = int(Nv)
            R["exp"][c][nm] = e
            print(f"  {c} {nm:10} lin={e['linear']:.3f} null={e['null']:.3f} "
                  f"sub={e['sub']:.3f} mlp={e['mlp']['acc']:.3f}@L{e['mlp']['layer']} "
                  f"heldout={e.get('heldout', float('nan')):.3f}", flush=True)
    fp = f"{a.root}/analysis/exp_{a.tag}.json"
    json.dump(R, open(fp, "w"), indent=1)
    print("saved ->", fp)


if __name__ == "__main__":
    main()
