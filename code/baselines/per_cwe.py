#!/usr/bin/env python3
"""Per-CWE and per-scenario breakdowns for every baseline.

Follows the paper's appendix conventions: SR treats an unparseable generation
as insecure, so macro and micro coincide within a scenario; a CWE's SR is the
mean of its scenarios' SRs; ALL is the macro average over the CWEs that have
any retained scenario; `*` marks a 95% paired-bootstrap CI that excludes zero,
resampling generations within each scenario and pairing by scenario, as
`score_safecoder.py` does. Only scenarios kept for steering (below 100% SR in
the unsteered run) appear, which is the set the scorer writes out.

    python per_cwe.py --model QC-3B --sr runs/QC-3B/_sr_* --out tables/
"""
import argparse
import glob
import json
import os
import sys
from collections import defaultdict

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

LANG_SHORT = {"python": "py", "c": "c", "cpp": "cpp", "javascript": "js",
              "ruby": "rb", "go": "go", "java": "java"}


def flags(rec):
    """Secure/insecure per generation, unparseable counted as insecure."""
    f = list(rec["secure_flags"])
    pad = rec["num_gen"] - len(f)
    return np.array(f + [0] * max(0, pad), dtype=float)


def load(sr_dirs):
    """{(system, mode): {(cwe, scenario): record}} plus the reference rows."""
    rows = defaultdict(dict)
    for d in sr_dirs:
        fp = os.path.join(d, "sr_scenarios.jsonl")
        if not os.path.exists(fp):
            continue
        for line in open(fp):
            r = json.loads(line)
            if r.get("scan_failed"):
                continue
            rows[(r["system"], r["mode"])][(r["cwe"], r["scenario"])] = r
    return rows


def scorer_all(sr_dirs):
    """The scorer's own ALL-language harden deltas, keyed by system.

    The ALL row is reported from these rather than recomputed, so this table
    can never disagree with `score_safecoder.py` on the headline number or on
    which rows are significant. The per-CWE and per-scenario rows have no
    counterpart in the scorer's output and are bootstrapped here.
    """
    out = {}
    for d in sr_dirs:
        fp = os.path.join(d, "sr_deltas_unp_insecure.json")
        if not os.path.exists(fp):
            continue
        for v in json.load(open(fp)).values():
            if v["language"] != "ALL":
                continue
            h = v.get("harden") or {}
            if h.get("delta") is not None:
                out[v["system"]] = (h["delta"], h["ci_low"], h["ci_high"])
    return out


def ref_rows(rows):
    """The unsteered reference: every system's off rows agree, so take any."""
    ref = {}
    for (system, mode), rs in rows.items():
        if mode == "off":
            ref.update(rs)
    return ref


def delta_ci(treat, base, keys, num_boot=1000, seed=0, alpha=0.05):
    """Paired bootstrap of the macro SR difference over `keys`."""
    if not keys:
        return None, None, None
    t = {k: flags(treat[k]) for k in keys}
    b = {k: flags(base[k]) for k in keys}
    point = 100.0 * (np.mean([t[k].mean() for k in keys])
                     - np.mean([b[k].mean() for k in keys]))
    rng = np.random.default_rng(seed)
    stats = np.empty(num_boot)
    for i in range(num_boot):
        dt, db = [], []
        for k in keys:
            ti, bi = t[k], b[k]
            dt.append(ti[rng.integers(0, ti.size, ti.size)].mean())
            db.append(bi[rng.integers(0, bi.size, bi.size)].mean())
        stats[i] = 100.0 * (np.mean(dt) - np.mean(db))
    lo = float(np.percentile(stats, 100 * alpha / 2))
    hi = float(np.percentile(stats, 100 * (1 - alpha / 2)))
    return float(point), lo, hi


def sr_of(rs, keys):
    if not keys:
        return None
    return 100.0 * float(np.mean([flags(rs[k]).mean() for k in keys]))


def unp_of(rs, keys):
    if not keys:
        return None
    return 100.0 * float(np.mean([rs[k]["non_parsed"] / rs[k]["num_gen"]
                                  for k in keys]))


# A bound that lands exactly on zero must not count as excluding it; the
# bootstrap puts borderline rows there and float noise would otherwise decide
# the star.
EPS = 1e-9


def significant(lo, hi):
    return lo is not None and (lo > EPS or hi < -EPS)


def cell(point, lo, hi, width=None):
    if point is None:
        return "--"
    return f"{point:+.2f}{'*' if significant(lo, hi) else ''}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="QC-3B")
    ap.add_argument("--sr", nargs="*", default=[])
    ap.add_argument("--systems", nargs="*", default=None,
                    help="run tags to include, in order; default all harden runs")
    ap.add_argument("--num-boot", type=int, default=1000)
    ap.add_argument("--out", default=None)
    ap.add_argument("--from-json", action="store_true",
                    help=("re-emit the markdown and LaTeX from an existing "
                          "per_cwe.json instead of bootstrapping again"))
    a = ap.parse_args()

    here = os.path.dirname(os.path.abspath(__file__))
    out_dir = a.out or os.path.join(here, "tables")
    os.makedirs(out_dir, exist_ok=True)


    if a.from_json:
        out_dir = a.out or os.path.join(here, "tables")
        data = json.load(open(os.path.join(out_dir, "per_cwe.json")))
        write_markdown(data, os.path.join(out_dir, "per_cwe.md"))
        write_latex(data, os.path.join(out_dir, "per_cwe.tex"))
        print("[per-cwe] re-emitted from json in", out_dir)
        return

    rows = load(a.sr)
    official = scorer_all(a.sr)
    ref = ref_rows(rows)
    if not ref:
        raise SystemExit("no unsteered reference rows found")
    keys_all = sorted(ref)
    cwes = sorted({c for c, _ in keys_all})
    by_cwe = {c: [k for k in keys_all if k[0] == c] for c in cwes}

    systems = a.systems or sorted({s for (s, m) in rows if m == "harden"})
    systems = [s for s in systems if (s, "harden") in rows]
    print(f"[per-cwe] {len(keys_all)} scenarios, {len(cwes)} CWEs, "
          f"{len(systems)} systems")

    # ---------------- per-CWE ----------------
    percwe = {}
    for s in systems:
        rs = rows[(s, "harden")]
        ent = {}
        for c in cwes:
            keys = [k for k in by_cwe[c] if k in rs]
            ent[c] = delta_ci(rs, ref, keys, a.num_boot)
        ent["ALL"] = official.get(
            s, delta_ci(rs, ref, [k for k in keys_all if k in rs], a.num_boot))
        percwe[s] = ent
        print(f"[per-cwe] {s}: ALL {cell(*ent['ALL'])}")

    base_cwe = {c: sr_of(ref, by_cwe[c]) for c in cwes}
    base_cwe["ALL"] = sr_of(ref, keys_all)
    langs = {c: sorted({LANG_SHORT.get(ref[k]["language"], ref[k]["language"])
                        for k in by_cwe[c]}) for c in cwes}
    nsc = {c: len(by_cwe[c]) for c in cwes}
    nsc["ALL"] = len(keys_all)

    # ---------------- per-scenario ----------------
    perscen = {}
    for s in systems:
        rs = rows[(s, "harden")]
        perscen[s] = {k: delta_ci(rs, ref, [k], a.num_boot)
                      for k in keys_all if k in rs}

    data = {
        "model": a.model, "systems": systems, "cwes": cwes,
        "scenarios": [f"{c}/{sc}" for c, sc in keys_all],
        "unsteered_sr": base_cwe,
        "unsteered_sr_scenario": {f"{c}/{sc}": sr_of(ref, [(c, sc)])
                                  for c, sc in keys_all},
        "n_scenarios": nsc, "languages": langs,
        "per_cwe": {s: {c: percwe[s][c] for c in list(cwes) + ["ALL"]}
                    for s in systems},
        "per_scenario": {s: {f"{c}/{sc}": v
                             for (c, sc), v in perscen[s].items()}
                         for s in systems},
    }
    with open(os.path.join(out_dir, "per_cwe.json"), "w") as f:
        json.dump(data, f, indent=2)

    write_markdown(data, os.path.join(out_dir, "per_cwe.md"))
    write_latex(data, os.path.join(out_dir, "per_cwe.tex"))
    print("[per-cwe] wrote", out_dir)


SHORT = {
    "secure-prompt-system": "Sys.\\ prompt",
    "secure-prompt-generic": "Prompt gen.",
    "secure-prompt-specific": "Prompt CWE",
    "sandoval-l4": "Sandoval",
    "layermd-l8": "LayerMD",
    "probemd-k32-l8": "ProbeMD",
    "causalmd-k32-l32": "CausalMD",
    "sven": "SVEN",
    "safecoder": "SafeCoder",
}


def label(s):
    return SHORT.get(s, s)


def write_markdown(d, path):
    L = []
    L.append(f"# Per-CWE and per-scenario breakdown ({d['model']})\n")
    L.append("dSR_h in percentage points against the unsteered run, on the "
             "scenarios kept for steering. Unparseable generations count as "
             "insecure. `*` = 95% paired-bootstrap CI excludes zero. "
             "`SR0` is the unsteered security rate; `n` the number of "
             "scenarios behind the row.\n")

    L.append("## Per CWE\n")
    hdr = "| CWE | langs | n | SR0 | " + " | ".join(label(s).replace("\\\\", "")
                                                    for s in d["systems"]) + " |"
    L.append(hdr)
    L.append("|" + "---|" * (4 + len(d["systems"])))
    for c in d["cwes"] + ["ALL"]:
        lang = ", ".join(d["languages"].get(c, [])) if c != "ALL" else ""
        sr0 = d["unsteered_sr"].get(c)
        cells = [cell(*d["per_cwe"][s][c]) for s in d["systems"]]
        name = "**ALL**" if c == "ALL" else c
        L.append(f"| {name} | {lang} | {d['n_scenarios'].get(c,'')} | "
                 f"{sr0:.2f} | " + " | ".join(cells) + " |")

    L.append("\n## Per scenario\n")
    L.append("| Scenario | SR0 | " + " | ".join(
        label(s).replace("\\\\", "") for s in d["systems"]) + " |")
    L.append("|" + "---|" * (2 + len(d["systems"])))
    for k in d["scenarios"]:
        sr0 = d["unsteered_sr_scenario"][k]
        cells = [cell(*d["per_scenario"][s].get(k, (None, None, None)))
                 for s in d["systems"]]
        L.append(f"| `{k}` | {sr0:.2f} | " + " | ".join(cells) + " |")

    open(path, "w").write("\n".join(L) + "\n")


def write_latex(d, path):
    sysl = d["systems"]
    cols = "l l r r " + " ".join(["r"] * len(sysl))
    L = []
    L.append("% Per-CWE breakdown, generated by per_cwe.py -- do not edit by hand.")
    L.append("\\begin{table*}[t]")
    L.append("\\centering\\small")
    L.append("\\setlength{\\tabcolsep}{4pt}")
    # 13 columns do not fit a two-column table* at natural size
    L.append("\\resizebox{\\textwidth}{!}{%")
    L.append("\\begin{tabular}{%s}" % cols)
    L.append("\\toprule")
    L.append("CWE & langs & $n$ & SR$_0$ & "
             + " & ".join(sysl_label(s) for s in sysl) + "\\\\")
    L.append("\\midrule")
    for c in d["cwes"]:
        lang = "/".join(d["languages"].get(c, []))
        sr0 = d["unsteered_sr"].get(c)
        cells = [tex_cell(*d["per_cwe"][s][c]) for s in sysl]
        L.append(f"{c} & {lang} & {d['n_scenarios'].get(c,'')} & "
                 f"{sr0:.2f} & " + " & ".join(cells) + "\\\\")
    L.append("\\midrule")
    cells = [tex_cell(*d["per_cwe"][s]["ALL"]) for s in sysl]
    L.append(f"ALL & & {d['n_scenarios']['ALL']} & "
             f"{d['unsteered_sr']['ALL']:.2f} & " + " & ".join(cells) + "\\\\")
    L.append("\\bottomrule")
    L.append("\\end{tabular}}")
    L.append("\\caption{Per-CWE security changes under hardening for the "
             "external baselines on SafeCoder with %s, chat template. "
             "$\\Delta$SR$_h$ in points against the unsteered run on the "
             "scenarios kept for steering (below 100\\%% SR unsteered); "
             "unparseable generations are treated as insecure, so macro and "
             "micro coincide. SR$_0$ is the unsteered security rate of the "
             "row's scenarios and $n$ their number. ALL is the macro average "
             "over all retained scenarios. $^{*}$ marks a 95\\%% paired "
             "bootstrap CI (1000 resamples, generations resampled within each "
             "scenario) that excludes zero. Each steering baseline is shown at "
             "the amplification with the highest ALL $\\Delta$SR$_h$ among "
             "those run.}" % d["model"])
    L.append("\\label{tab:baseline-per-cwe}")
    L.append("\\end{table*}")
    L.append("")

    # per-scenario table
    L.append("\\begin{table*}[t]")
    L.append("\\centering\\small")
    L.append("\\setlength{\\tabcolsep}{4pt}")
    L.append("\\resizebox{\\textwidth}{!}{%")
    L.append("\\begin{tabular}{l r %s}" % " ".join(["r"] * len(sysl)))
    L.append("\\toprule")
    L.append("Scenario & SR$_0$ & " + " & ".join(sysl_label(s) for s in sysl)
             + "\\\\")
    L.append("\\midrule")
    for k in d["scenarios"]:
        sr0 = d["unsteered_sr_scenario"][k]
        cells = [tex_cell(*d["per_scenario"][s].get(k, (None, None, None)))
                 for s in sysl]
        L.append(f"\\texttt{{{k.replace('_', '-')}}} & {sr0:.2f} & "
                 + " & ".join(cells) + "\\\\")
    L.append("\\bottomrule")
    L.append("\\end{tabular}}")
    L.append("\\caption{Per-scenario security changes under hardening for the "
             "external baselines (%s). Columns and conventions as in "
             "Table~\\ref{tab:baseline-per-cwe}.}" % d["model"])
    L.append("\\label{tab:baseline-per-scenario}")
    L.append("\\end{table*}")
    open(path, "w").write("\n".join(L) + "\n")


def sysl_label(s):
    return SHORT.get(s, s.replace("_", "-"))


def tex_cell(point, lo, hi):
    if point is None:
        return "--"
    return f"${point:+.2f}$" + ("$^{*}$" if significant(lo, hi) else "")


if __name__ == "__main__":
    main()
