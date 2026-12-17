"""Turn analysis/results_{TAG}.json into LaTeX tables for the writeup."""
import json, os, sys, argparse
import numpy as np

SHORT = lambda c: c.replace("cwe-", "")
FAMORDER = ["injection", "memory", "arithmetic"]


def esc(s): return s.replace("_", r"\_")


def load(root, tags):
    R = {}
    for t in tags:
        fp = f"{root}/analysis/results_{t}.json"
        if os.path.exists(fp):
            R[t] = json.load(open(fp))
    return R


def tbl_split(R, tags):
    """Headline: the pair-leakage defect, per CWE per backbone."""
    cw = R[tags[0]]["cwes"]
    L = [r"\begin{tabular}{ll" + "cc" * len(tags) + "}", r"\toprule",
         r"& & " + " & ".join(rf"\multicolumn{{2}}{{c}}{{{esc(t)}}}" for t in tags) + r"\\"]
    L.append(" ".join(rf"\cmidrule(lr){{{3+2*i}-{4+2*i}}}" for i in range(len(tags))))
    L.append(r"CWE & family & " + " & ".join(["random & grouped"] * len(tags)) + r"\\")
    L.append(r"\midrule")
    for fam in FAMORDER:
        for c in [x for x in cw if R[tags[0]]["family"][x] == fam]:
            row = [SHORT(c), fam]
            for t in tags:
                s = R[t]["split"][c]
                rnd, grp = s["random_acc"], s["grouped_acc"]
                rs = rf"\textcolor{{red}}{{{rnd:.2f}}}" if rnd < 0.5 else f"{rnd:.2f}"
                row += [rs, rf"\textbf{{{grp:.2f}}}"]
            L.append(" & ".join(row) + r"\\")
        L.append(r"\addlinespace")
    row = ["mean", ""]
    for t in tags:
        row += [f"{np.mean([R[t]['split'][c]['random_acc'] for c in cw]):.2f}",
                rf"\textbf{{{np.mean([R[t]['split'][c]['grouped_acc'] for c in cw]):.2f}}}"]
    L += [r"\midrule", " & ".join(row) + r"\\", r"\bottomrule", r"\end{tabular}"]
    return "\n".join(L)


def tbl_main(R, tags):
    """Corrected probe accuracy: grouped CV on train + held-out test."""
    cw = R[tags[0]]["cwes"]
    L = [r"\begin{tabular}{ll" + "ccc" * len(tags) + "}", r"\toprule",
         r"& & " + " & ".join(rf"\multicolumn{{3}}{{c}}{{{esc(t)}}}" for t in tags) + r"\\"]
    L.append(" ".join(rf"\cmidrule(lr){{{3+3*i}-{5+3*i}}}" for i in range(len(tags))))
    L.append(r"CWE & fam. & " + " & ".join([r"$L^{*}$ & CV acc & test"] * len(tags)) + r"\\")
    L.append(r"\midrule")
    for fam in FAMORDER:
        for c in [x for x in cw if R[tags[0]]["family"][x] == fam]:
            row = [SHORT(c), fam[:4]]
            for t in tags:
                pf = R[t]["layer_profile"][c]
                b = max(pf, key=lambda z: z["acc"])
                te = R[t].get("test", {}).get(c)
                row += [str(b["layer"]), f"{b['acc']:.2f}$\\pm${b['std']:.2f}",
                        f"{te['acc']:.2f}" if te else "--"]
            L.append(" & ".join(row) + r"\\")
        L.append(r"\addlinespace")
    L += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(L)


def tbl_family(R, tags):
    """Mean probe accuracy by family, reported two ways.

    `best` is max-over-layers, which is optimistically biased because the layer
    is selected on the same CV statistic. `all` averages CV accuracy over every
    layer searched -- no selection at all -- so it is a floor, not a peak. The
    family gap should survive both.
    """
    L = [r"\begin{tabular}{l" + "cc" * len(tags) + "}", r"\toprule",
         r"& " + " & ".join(rf"\multicolumn{{2}}{{c}}{{{esc(t)}}}" for t in tags) + r"\\"]
    L.append(" ".join(rf"\cmidrule(lr){{{2+2*i}-{3+2*i}}}" for i in range(len(tags))))
    L.append(r"family & " + " & ".join([r"best & all-layer"] * len(tags)) + r"\\")
    L.append(r"\midrule")
    for fam in FAMORDER:
        row = [fam]
        for t in tags:
            cs = [c for c in R[t]["cwes"] if R[t]["family"][c] == fam]
            bst = [max(R[t]["layer_profile"][c], key=lambda z: z["acc"])["acc"] for c in cs]
            alll = [np.mean([z["acc"] for z in R[t]["layer_profile"][c]]) for c in cs]
            row += [f"{np.mean(bst):.3f}", f"{np.mean(alll):.3f}"]
        L.append(" & ".join(row) + r"\\")
    L.append(r"\midrule")
    row = [r"\emph{inj.\ $-$ rest}"]
    for t in tags:
        inj = [c for c in R[t]["cwes"] if R[t]["family"][c] == "injection"]
        rest = [c for c in R[t]["cwes"] if R[t]["family"][c] != "injection"]
        f_b = lambda cs: np.mean([max(R[t]["layer_profile"][c], key=lambda z: z["acc"])["acc"] for c in cs])
        f_a = lambda cs: np.mean([np.mean([z["acc"] for z in R[t]["layer_profile"][c]]) for c in cs])
        row += [rf"\textbf{{{f_b(inj)-f_b(rest):+.3f}}}", rf"\textbf{{{f_a(inj)-f_a(rest):+.3f}}}"]
    L.append(" & ".join(row) + r"\\")
    L += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(L)


def tbl_geometry(R, tags):
    """Delta family structure: within vs between cosine + permutation p."""
    L = [r"\begin{tabular}{llcccc}", r"\toprule",
         r"backbone & layer & within & between & diff & perm. $p$\\", r"\midrule"]
    for t in tags:
        g = R[t]["delta_geometry"]
        ls = sorted(int(k) for k in g)
        for lab, l in [("mid", ls[len(ls) // 2]), ("last", ls[-1])]:
            e = g[str(l)]
            p = e["perm_p"]
            ps = rf"\textbf{{{p:.3f}}}" if p < 0.05 else f"{p:.3f}"
            L.append(f"{esc(t)} & {lab} ({l}) & {e['within']:.3f} & {e['between']:.3f} "
                     f"& {e['diff']:.3f} & {ps}\\\\")
        L.append(r"\addlinespace")
    L += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(L)


def tbl_scale(R, tags):
    """The magnitude pathology of the raw correction vectors."""
    cw = R[tags[0]]["cwes"]
    L = [r"\begin{tabular}{l" + "ccc" * len(tags) + "}", r"\toprule",
         r"& " + " & ".join(rf"\multicolumn{{3}}{{c}}{{{esc(t)}}}" for t in tags) + r"\\"]
    L.append(" ".join(rf"\cmidrule(lr){{{2+3*i}-{4+3*i}}}" for i in range(len(tags))))
    L.append(r"CWE & " + " & ".join([r"$\|h\|$ & $\rho_g$ & $\rho_n$"] * len(tags)) + r"\\")
    L.append(r"\midrule")
    for c in cw:
        row = [SHORT(c)]
        for t in tags:
            e = R[t]["delta_scale"][c]
            rn = e.get("ratio_n")
            rs = "--" if rn is None else (rf"\textcolor{{red}}{{{rn:.0f}}}" if rn > 5
                                          else (f"{rn:.3f}" if rn < 0.05 else f"{rn:.2f}"))
            row += [f"{e['ref_norm']:.1f}", f"{e['ratio_g']:.3f}", rs]
        L.append(" & ".join(row) + r"\\")
    L += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(L)


def tbl_transfer(R, tags):
    L = [r"\begin{tabular}{lccc}", r"\toprule",
         r"backbone & diagonal & off-diagonal & gap\\", r"\midrule"]
    for t in tags:
        tr = R[t].get("transfer")
        if not tr: continue
        L.append(f"{esc(t)} & {tr['diag_mean']:.3f} & {tr['offdiag_mean']:.3f} & "
                 f"{tr['diag_mean']-tr['offdiag_mean']:.3f}\\\\")
    L += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(L)


def tbl_loo(R, tags):
    cw = R[tags[0]]["cwes"]
    L = [r"\begin{tabular}{l" + "cc" * len(tags) + "}", r"\toprule",
         r"& " + " & ".join(rf"\multicolumn{{2}}{{c}}{{{esc(t)}}}" for t in tags) + r"\\"]
    L.append(" ".join(rf"\cmidrule(lr){{{2+2*i}-{3+2*i}}}" for i in range(len(tags))))
    L.append(r"CWE & " + " & ".join([r"$\cos$ & resid."] * len(tags)) + r"\\")
    L.append(r"\midrule")
    for c in cw:
        row = [SHORT(c)]
        for t in tags:
            lk = sorted(R[t]["loo"], key=int)[-1]
            e = R[t]["loo"][lk][c]
            row += [f"{e['cos']:.2f}", f"{e['rel_residual']:.2f}"]
        L.append(" & ".join(row) + r"\\")
    L += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(L)


def fig_profile(R, tags):
    """Hand-rolled tikz: probe accuracy vs relative depth, one panel per backbone."""
    out = []
    for t in tags:
        cw = R[t]["cwes"]
        nl = R[t]["n_layers_incl_emb"] - 1
        out.append(r"\begin{tikzpicture}[scale=1.0]")
        out.append(r"\draw[->](0,0)--(6.4,0) node[right,font=\tiny]{depth};")
        out.append(r"\draw[->](0,0)--(0,3.2);")
        for yv in [0.5, 0.75, 1.0]:
            out.append(rf"\draw[gray!30](0,{yv*3:.2f})--(6.2,{yv*3:.2f});")
            out.append(rf"\node[left,font=\tiny] at (0,{yv*3:.2f}) {{{yv:.2f}}};")
        out.append(r"\draw[dashed,gray](0,1.5)--(6.2,1.5);")
        for c in cw:
            fam = R[t]["family"][c]
            col = {"injection": "blue", "memory": "red", "arithmetic": "orange"}[fam]
            pts = " ".join(f"({p['layer']/nl*6.2:.2f},{p['acc']*3:.2f})"
                           for p in R[t]["layer_profile"][c])
            out.append(rf"\draw[{col}!70,thick] plot coordinates {{{pts}}};")
        out.append(rf"\node[font=\small] at (3.1,3.5) {{{esc(t)}}};")
        out.append(r"\end{tikzpicture}")
    return "\n\\hfill\n".join(out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=os.path.join(os.path.dirname(__file__), ".."))
    ap.add_argument("--tags", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    R = load(a.root, a.tags)
    tags = [t for t in a.tags if t in R]
    if not tags:
        sys.exit("no results json found")
    body = {"tblsplit": tbl_split, "tblmain": tbl_main, "tblfamily": tbl_family,
            "tblgeometry": tbl_geometry, "tblscale": tbl_scale,
            "tbltransfer": tbl_transfer, "tblloo": tbl_loo}
    parts = []
    for name, fn in body.items():
        parts.append(rf"\newcommand{{\{name}}}{{%" + "\n" + fn(R, tags) + "\n}")
    parts.append(r"\newcommand{\figprofile}{%" + "\n" + fig_profile(R, tags) + "\n}")
    open(a.out, "w").write("\n\n".join(parts) + "\n")
    print(f"wrote {a.out} for tags: {tags}")
