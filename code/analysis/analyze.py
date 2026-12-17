"""Produce every number used in the writeup, for one backbone.

Emits analysis/results_{TAG}.json. Pure CPU, reads cached representations and
the probes trained by src/train_probe.py.
"""
import argparse, json, os, itertools, sys
import numpy as np, torch
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import KFold

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from utils import CWES

FAMILY = {"cwe-022": "injection", "cwe-078": "injection", "cwe-079": "injection",
          "cwe-089": "injection", "cwe-125": "memory", "cwe-476": "memory",
          "cwe-787": "memory", "cwe-416": "memory", "cwe-190": "arithmetic"}


def load(repr_dir, cwe, split):
    return torch.load(f"{repr_dir}/{cwe}_{split}.pt", map_location="cpu",
                      weights_only=False)["hidden_states"].float()


def xy(hs, layer):
    N = hs.shape[0]
    X = torch.cat([hs[:, 0, layer, :], hs[:, 1, layer, :]]).numpy()
    y = np.concatenate([np.ones(N), np.zeros(N)]).astype(int)
    return X, y, N


def grouped_cv_acc(X, y, N, folds=5, C=1.0, seed=0):
    """Both versions of a function always stay on the same side."""
    kf = KFold(n_splits=min(folds, N), shuffle=True, random_state=seed)
    out = []
    for f_tr, f_va in kf.split(np.arange(N)):
        tr = np.concatenate([f_tr, f_tr + N]); va = np.concatenate([f_va, f_va + N])
        m = LogisticRegression(max_iter=3000, C=C).fit(X[tr], y[tr])
        out.append(m.score(X[va], y[va]))
    return float(np.mean(out)), float(np.std(out))


def random_cv_acc(X, y, N, folds=5, C=1.0, seed=0):
    """The buggy split: rows shuffled independently, twins can straddle."""
    kf = KFold(n_splits=folds, shuffle=True, random_state=seed)
    out = []
    for tr, va in kf.split(np.arange(2 * N)):
        m = LogisticRegression(max_iter=3000, C=C).fit(X[tr], y[tr])
        out.append(m.score(X[va], y[va]))
    return float(np.mean(out)), float(np.std(out))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    ap.add_argument("--root", default=os.path.join(os.path.dirname(__file__), ".."))
    ap.add_argument("--stride", type=int, default=1)
    a = ap.parse_args()
    repr_dir = f"{a.root}/representations/{a.tag}"
    probe_dir = f"{a.root}/probes/{a.tag}"
    cwes = [c for c in CWES if os.path.exists(f"{repr_dir}/{c}_train.pt")]
    tr = {c: load(repr_dir, c, "train") for c in cwes}
    va = {c: load(repr_dir, c, "val") for c in cwes}
    L, d = tr[cwes[0]].shape[2], tr[cwes[0]].shape[3]
    R = {"tag": a.tag, "n_layers_incl_emb": L, "d": d, "cwes": cwes,
         "family": {c: FAMILY[c] for c in cwes},
         "n_train_pairs": {c: int(tr[c].shape[0]) for c in cwes},
         "n_val_pairs": {c: int(va[c].shape[0]) for c in cwes}}
    layers = list(range(0, L, a.stride))

    # --- A. split-bug demonstration: grouped vs random, per CWE, best over layers
    print("[A] split comparison", flush=True)
    R["split"] = {}
    for c in cwes:
        g_best = r_best = -1; g_sd = r_sd = 0.0; gl = rl = -1
        for l in layers:
            X, y, N = xy(tr[c], l)
            gm, gs = grouped_cv_acc(X, y, N)
            rm, rs = random_cv_acc(X, y, N)
            if gm > g_best: g_best, g_sd, gl = gm, gs, l
            if rm > r_best: r_best, r_sd, rl = rm, rs, l
        R["split"][c] = {"grouped_acc": g_best, "grouped_std": g_sd, "grouped_layer": gl,
                         "random_acc": r_best, "random_std": r_sd, "random_layer": rl}
        print(f"   {c}: grouped {g_best:.3f}@L{gl}  random {r_best:.3f}@L{rl}", flush=True)

    # --- B. full layer profile under the corrected split
    print("[B] layer profiles", flush=True)
    R["layer_profile"] = {}
    for c in cwes:
        prof = []
        for l in layers:
            X, y, N = xy(tr[c], l)
            m, s = grouped_cv_acc(X, y, N)
            prof.append({"layer": l, "acc": m, "std": s})
        R["layer_profile"][c] = prof
        b = max(prof, key=lambda z: z["acc"])
        print(f"   {c}: max {b['acc']:.3f}+-{b['std']:.3f} @L{b['layer']}", flush=True)

    # --- C. held-out test using the shipped probes
    if os.path.isdir(probe_dir):
        print("[C] held-out test", flush=True)
        R["test"] = {}
        for c in cwes:
            fp = f"{probe_dir}/{c}_probe.pt"
            if not os.path.exists(fp): continue
            pk = torch.load(fp, map_location="cpu", weights_only=False)
            l = pk["best_layer"]; W = pk["state_dict"]["output.weight"]; b = pk["state_dict"]["output.bias"]
            h = va[c][:, :, l, :]; N = h.shape[0]
            X = torch.cat([h[:, 0, :], h[:, 1, :]]); Y = torch.cat([torch.ones(N), torch.zeros(N)]).long()
            pred = (X @ W.T + b).argmax(-1)
            R["test"][c] = {"layer": int(l), "acc": float((pred == Y).float().mean()),
                            "acc_secure": float((pred[:N] == 1).float().mean()),
                            "acc_vulnerable": float((pred[N:] == 0).float().mean()),
                            "n_pairs": int(N), "cv_acc": pk["val_acc"],
                            "cv_std": pk.get("val_acc_std", 0.0)}

    # --- D. Delta family structure + permutation test
    print("[D] delta geometry", flush=True)
    R["delta_geometry"] = {}
    lab = np.array([FAMILY[c] for c in cwes]); n = len(cwes)
    pairs = list(itertools.combinations(range(n), 2))
    for l in layers:
        D = torch.stack([tr[c][:, 0, l, :].mean(0) - tr[c][:, 1, l, :].mean(0) for c in cwes])
        Dn = (D / D.norm(dim=1, keepdim=True)).numpy(); Cm = Dn @ Dn.T
        w = np.array([Cm[i, j] for i, j in pairs if lab[i] == lab[j]])
        bt = np.array([Cm[i, j] for i, j in pairs if lab[i] != lab[j]])
        obs = w.mean() - bt.mean()
        rng = np.random.default_rng(0); null = np.empty(10000)
        for k in range(10000):
            pl = rng.permutation(lab)
            null[k] = (np.array([Cm[i, j] for i, j in pairs if pl[i] == pl[j]]).mean()
                       - np.array([Cm[i, j] for i, j in pairs if pl[i] != pl[j]]).mean())
        R["delta_geometry"][str(l)] = {
            "within": float(w.mean()), "between": float(bt.mean()), "diff": float(obs),
            "perm_p": float((np.sum(null >= obs) + 1) / 10001),
            "mean_abs_offdiag": float(np.abs(Cm[~np.eye(n, dtype=bool)]).mean()),
            "cos": Cm.tolist()}

    # --- E. scale pathology of the raw correction vectors
    print("[E] delta scale", flush=True)
    R["delta_scale"] = {}
    for c in cwes:
        pf = R["layer_profile"][c]; l = max(pf, key=lambda z: z["acc"])["layer"]
        h = tr[c][:, :, l, :].reshape(-1, d)
        ref = float(h.norm(dim=-1).mean())
        dg = float((tr[c][:, 0, l, :].mean(0) - tr[c][:, 1, l, :].mean(0)).norm())
        e = {"layer": l, "ref_norm": ref, "delta_g": dg, "ratio_g": dg / max(ref, 1e-8)}
        fp = f"{probe_dir}/{c}_probe.pt"
        if os.path.exists(fp):
            pk = torch.load(fp, map_location="cpu", weights_only=False)
            lp = pk["best_layer"]
            hh = tr[c][:, :, lp, :].reshape(-1, d)
            refn = float(hh.norm(dim=-1).mean())
            W = pk["state_dict"]["output.weight"]
            dn = float((W[1] - W[0]).norm())
            e.update({"probe_layer": int(lp), "ref_norm_probe_layer": refn,
                      "delta_n": dn, "ratio_n": dn / max(refn, 1e-8)})
        R["delta_scale"][c] = e

    # --- F. leave-one-out reconstruction of Delta from the other CWEs
    print("[F] LOO reconstruction", flush=True)
    R["loo"] = {}
    for l in [L // 2, L - 1]:
        D = torch.stack([tr[c][:, 0, l, :].mean(0) - tr[c][:, 1, l, :].mean(0) for c in cwes])
        e = {}
        for j, c in enumerate(cwes):
            A = torch.cat([D[:j], D[j + 1:]]).T
            sol = torch.linalg.lstsq(A, D[j].unsqueeze(1)).solution
            rec = (A @ sol).squeeze(1)
            e[c] = {"cos": float(torch.nn.functional.cosine_similarity(rec, D[j], dim=0)),
                    "rel_residual": float((D[j] - rec).norm() / D[j].norm())}
        R["loo"][str(l)] = e

    # --- G. cross-CWE probe transfer
    if os.path.isdir(probe_dir):
        print("[G] cross-CWE transfer", flush=True)
        M = np.zeros((len(cwes), len(cwes)))
        for i, ci in enumerate(cwes):
            fp = f"{probe_dir}/{ci}_probe.pt"
            if not os.path.exists(fp): continue
            pk = torch.load(fp, map_location="cpu", weights_only=False)
            l = pk["best_layer"]; W = pk["state_dict"]["output.weight"]; b = pk["state_dict"]["output.bias"]
            for j, cj in enumerate(cwes):
                h = va[cj][:, :, l, :]; N = h.shape[0]
                X = torch.cat([h[:, 0, :], h[:, 1, :]]); Y = torch.cat([torch.ones(N), torch.zeros(N)]).long()
                M[i, j] = float(((X @ W.T + b).argmax(-1) == Y).float().mean())
        R["transfer"] = {"matrix": M.tolist(),
                         "diag_mean": float(np.diag(M).mean()),
                         "offdiag_mean": float(M[~np.eye(len(cwes), dtype=bool)].mean())}

    os.makedirs(f"{a.root}/analysis", exist_ok=True)
    fp = f"{a.root}/analysis/results_{a.tag}.json"
    json.dump(R, open(fp, "w"), indent=1)
    print("saved ->", fp)


if __name__ == "__main__":
    main()
