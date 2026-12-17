"""Grouped-CV probe accuracy over (readout x layer) for every CWE.

Answers: is the memory-family failure real, or an artifact of how tokens were
pooled? Diff-free readouts (last / code_mean / code_max) cannot be affected by
span-extraction defects, so they are the honest test.
"""
import argparse, json, os, sys
import numpy as np, torch
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import KFold

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from utils import CWES

FAM = {"cwe-022": "injection", "cwe-078": "injection", "cwe-079": "injection",
       "cwe-089": "injection", "cwe-125": "memory", "cwe-476": "memory",
       "cwe-787": "memory", "cwe-416": "memory", "cwe-190": "arithmetic"}


def cv(X, y, N, folds=5, seed=0):
    kf = KFold(n_splits=min(folds, N), shuffle=True, random_state=seed)
    out = []
    for f_tr, f_va in kf.split(np.arange(N)):
        tr = np.concatenate([f_tr, f_tr + N]); va = np.concatenate([f_va, f_va + N])
        m = LogisticRegression(max_iter=2000, C=1.0).fit(X[tr], y[tr])
        out.append(m.score(X[va], y[va]))
    return float(np.mean(out)), float(np.std(out))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    ap.add_argument("--root", default=os.path.join(os.path.dirname(__file__), ".."))
    ap.add_argument("--stride", type=int, default=4)
    a = ap.parse_args()
    rd = f"{a.root}/representations_pool/{a.tag}"
    cwes = [c for c in CWES if os.path.exists(f"{rd}/{c}_train.pt")]
    R = {"tag": a.tag, "cwes": cwes, "family": {c: FAM[c] for c in cwes}, "grid": {}}
    for c in cwes:
        b = torch.load(f"{rd}/{c}_train.pt", map_location="cpu", weights_only=False)
        hs = b["hidden_states"]                       # [N,2,P,L+1,d] fp16
        names = b["readouts"]; R["readouts"] = names
        N, _, P, L, d = hs.shape
        R["span_valid"] = R.get("span_valid", {})
        R["span_valid"][c] = b["span_valid"].float().mean(0).tolist()
        R["span_len"] = R.get("span_len", {})
        R["span_len"][c] = b["span_len"].float().mean(0).tolist()
        layers = list(range(0, L, a.stride))
        R["grid"][c] = {}
        for pi, nm in enumerate(names):
            prof = []
            for l in layers:
                X = torch.cat([hs[:, 0, pi, l, :], hs[:, 1, pi, l, :]]).float().numpy()
                y = np.concatenate([np.ones(N), np.zeros(N)]).astype(int)
                m, s = cv(X, y, N)
                prof.append({"layer": l, "acc": m, "std": s})
            R["grid"][c][nm] = prof
            best = max(prof, key=lambda z: z["acc"])
            print(f"  {c} {nm:10} best={best['acc']:.3f}+-{best['std']:.3f}@L{best['layer']} "
                  f"mean={np.mean([z['acc'] for z in prof]):.3f}", flush=True)
    fp = f"{a.root}/analysis/pool_{a.tag}.json"
    json.dump(R, open(fp, "w"), indent=1)
    print("saved ->", fp)


if __name__ == "__main__":
    main()
