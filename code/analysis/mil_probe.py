"""Probe every token, then aggregate the LOGITS -- vs pooling first.

Four heads on identical cached per-token states, same grouped folds:
  pool_mean  mean-pool hidden states, then probe      (what the pipeline does)
  pool_max   max-pool hidden states, then probe       (`code_max`)
  mil_max    probe each token, take MAX logit         "is ANY token vulnerable"
  mil_mean   probe each token, take MEAN logit

mil_* are trained MIL-style: every token in a bag inherits the bag label, then
the bag score is the aggregated per-token logit. A localised flaw (one bad
index) should favour mil_max if the signal exists at all.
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


def bags(hidden, li, n_tok):
    """-> list of [k_i, d] arrays, one per (example, version), and labels."""
    N = hidden.shape[0]
    X, y = [], []
    for v, lab in ((0, 1), (1, 0)):          # 0=secure(1), 1=vulnerable(0)
        for i in range(N):
            k = int(n_tok[i, v])
            X.append(hidden[i, v, li, :k, :].float().numpy())
            y.append(lab)
    return X, np.array(y)


def run_fold(Xtr, ytr, Xva, yva, mode):
    if mode.startswith("pool"):
        f = (lambda b: b.mean(0)) if mode == "pool_mean" else (lambda b: b.max(0))
        A = np.stack([f(b) for b in Xtr]); B = np.stack([f(b) for b in Xva])
        m = LogisticRegression(max_iter=2000).fit(A, ytr)
        return m.score(B, yva)
    # MIL: every token inherits its bag's label
    A = np.concatenate(Xtr, 0)
    la = np.concatenate([np.full(len(b), t) for b, t in zip(Xtr, ytr)])
    m = LogisticRegression(max_iter=2000).fit(A, la)
    agg = np.max if mode == "mil_max" else np.mean
    s = np.array([agg(m.decision_function(b)) for b in Xva])
    return float(((s > 0).astype(int) == yva).mean())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    ap.add_argument("--root", default=os.path.join(os.path.dirname(__file__), ".."))
    a = ap.parse_args()
    rd = f"{a.root}/representations_tok/{a.tag}"
    cwes = [c for c in CWES if os.path.exists(f"{rd}/{c}_train.pt")]
    if not cwes:
        sys.exit(f"no per-token cache under {rd}")
    R = {"tag": a.tag, "cwes": cwes, "family": {c: FAM[c] for c in cwes}, "res": {}}
    MODES = ["pool_mean", "pool_max", "mil_max", "mil_mean"]
    for c in cwes:
        b = torch.load(f"{rd}/{c}_train.pt", map_location="cpu", weights_only=False)
        hid, nt, layers = b["hidden"], b["n_tok"], b["layers"]
        N = hid.shape[0]
        R["res"][c] = {}
        for mode in MODES:
            best = (-1, None)
            for li, L in enumerate(layers):
                X, y = bags(hid, li, nt)
                kf = KFold(n_splits=min(5, N), shuffle=True, random_state=0)
                acc = []
                for f_tr, f_va in kf.split(np.arange(N)):
                    tr = np.concatenate([f_tr, f_tr + N]); va = np.concatenate([f_va, f_va + N])
                    acc.append(run_fold([X[i] for i in tr], y[tr],
                                        [X[i] for i in va], y[va], mode))
                m = float(np.mean(acc))
                if m > best[0]:
                    best = (m, {"acc": m, "sd": float(np.std(acc)), "layer": int(L)})
            R["res"][c][mode] = best[1]
            print(f"  {c} {mode:10} {best[1]['acc']:.3f}+-{best[1]['sd']:.3f} @L{best[1]['layer']}", flush=True)
    fp = f"{a.root}/analysis/mil_{a.tag}.json"
    json.dump(R, open(fp, "w"), indent=1)
    print("saved ->", fp)


if __name__ == "__main__":
    main()
