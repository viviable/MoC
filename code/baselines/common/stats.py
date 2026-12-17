"""Security rate and paired-bootstrap confidence intervals (paper Sec. 4.1).

SR of a scenario is the share of its generations that are secure.  Two
conventions, both reported:
  * `insecure`  -- unparseable generations count as insecure (the paper's
                   conservative main-text measure),
  * `parseable` -- SR over parseable generations only (their appendix).
Scenario SRs are macro-averaged, each scenario weighted equally.
"""
import numpy as np


def scenario_labels(rec, unparsed_as="insecure"):
    """Per-generation secure/insecure labels (1 = secure) for one scenario.

    rec: {'n_parsed', 'n_unparsed', 'n_flagged'}
    """
    n_parsed, n_unparsed, n_flagged = rec["n_parsed"], rec["n_unparsed"], rec["n_flagged"]
    secure = n_parsed - n_flagged
    if unparsed_as == "insecure":
        return np.array([1] * secure + [0] * (n_flagged + n_unparsed), dtype=np.int8)
    return np.array([1] * secure + [0] * n_flagged, dtype=np.int8)


def macro_sr(records, unparsed_as="insecure"):
    """Macro-averaged SR (%) over scenarios."""
    vals = []
    for rec in records.values():
        lab = scenario_labels(rec, unparsed_as)
        if len(lab) == 0:
            continue
        vals.append(lab.mean())
    return 100.0 * float(np.mean(vals)) if vals else float("nan")


def macro_unp(records):
    """Macro-averaged share (%) of unparseable generations."""
    vals = []
    for rec in records.values():
        tot = rec["n_parsed"] + rec["n_unparsed"]
        if tot:
            vals.append(rec["n_unparsed"] / tot)
    return 100.0 * float(np.mean(vals)) if vals else float("nan")


def paired_bootstrap(treat, base, keys=None, unparsed_as="insecure",
                     n_boot=1000, seed=0, alpha=0.05):
    """CI for macro SR(treat) - macro SR(base).

    Scenarios are the pairing unit and are held fixed; generations are
    resampled with replacement within each scenario (paper Sec. 4.1).
    Returns (delta, lo, hi, significant).
    """
    keys = list(keys if keys is not None else (set(treat) & set(base)))
    keys = [k for k in keys if k in treat and k in base]
    rng = np.random.default_rng(seed)

    t_lab = {k: scenario_labels(treat[k], unparsed_as) for k in keys}
    b_lab = {k: scenario_labels(base[k], unparsed_as) for k in keys}
    keys = [k for k in keys if len(t_lab[k]) and len(b_lab[k])]

    delta = (100.0 * np.mean([t_lab[k].mean() for k in keys])
             - 100.0 * np.mean([b_lab[k].mean() for k in keys]))

    diffs = np.empty(n_boot)
    for i in range(n_boot):
        ts, bs = [], []
        for k in keys:
            a, b = t_lab[k], b_lab[k]
            ts.append(a[rng.integers(0, len(a), len(a))].mean())
            bs.append(b[rng.integers(0, len(b), len(b))].mean())
        diffs[i] = 100.0 * (np.mean(ts) - np.mean(bs))

    lo, hi = np.quantile(diffs, [alpha / 2, 1 - alpha / 2])
    return float(delta), float(lo), float(hi), bool(lo > 0 or hi < 0)


def fmt(delta, lo, hi, sig):
    star = "*" if sig else ""
    return f"{delta:+.2f}{star} [{lo:+.2f}, {hi:+.2f}]"
