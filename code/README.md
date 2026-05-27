# MoC — Mixture of Linear Corrections

Reference implementation of *"A Mixture of Linear Corrections Generates Secure
Code"* (Yu et al., 2025, [arXiv:2507.09508](https://arxiv.org/abs/2507.09508)).

The code structure follows the `reasoning_models_probing` repo: cache hidden
states once, train cheap probes offline, then apply the resulting correction
vectors via a forward hook at inference time.

---

## Layout

```
code/
├── data/sven/                  # SVEN paired data (cwe-022.jsonl … cwe-787.jsonl) for train/val
├── src/
│   ├── utils.py                # CWE descriptions, prompt builder, vul-line span extractor
│   ├── get_representation.py   # forward LLM, dump per-block last-token hidden states
│   ├── probe_model.py          # LinearProbe / MLPProbe / PCAReducer / DynamicCorrectionNN
│   ├── train_probe.py          # per-CWE probe trainer (sweeps layers, picks best)
│   ├── test_probe.py           # per-CWE Acc / Accᵥ / Accₛ / F1 on val
│   ├── corrections.py          # g / n / r / t corrections (Sec. 3.2)
│   └── moc_generate.py         # inference-time hook + generation loop (Sec. 3.3)
├── scripts/
│   ├── run_all.sh              # end-to-end driver — run this one
│   ├── get_representation.sh   # step 1 only
│   ├── train_probe.sh          # step 2 only
│   ├── test_probe.sh           # step 3 only
│   ├── compute_corrections.sh  # step 4 only
│   ├── generate.sh             # step 5 only
│   └── example_prompts.jsonl   # placeholder prompts for step 5
├── requirements.txt
└── README.md
```

---

## Quickstart

```bash
pip install -r requirements.txt
chmod +x scripts/*.sh

# All five stages, default knobs (Qwen2.5-Coder-7B):
scripts/run_all.sh
```

Or run an individual step:

```bash
scripts/run_all.sh repr         # 1. cache hidden states for SVEN train+val
scripts/run_all.sh probe        # 2. train per-CWE probes (sweeps layers)
scripts/run_all.sh test_probe   # 3. evaluate probes on val
scripts/run_all.sh corrections  # 4. compute Δs vectors (all four methods by default)
scripts/run_all.sh generate     # 5. generate code with steering (harden + weaken)
```

---

## Configuration knobs

All scripts read these from the environment, with defaults shown:

| Var           | Default                       | What it controls                                    |
|---------------|-------------------------------|-----------------------------------------------------|
| `MODEL`       | `Qwen/Qwen2.5-Coder-7B`       | HF id (or local path) of the code LLM               |
| `TAG`         | basename of `MODEL`           | Short name used in output directories               |
| `FEW_SHOT`    | `2`                           | # of paired few-shot examples in each prompt        |
| `KIND`        | `linear`                      | Probe type: `linear`, `linear_pca`, `mlp`           |
| `LAYERS`      | `"-8 -7 -6 -5 -4 -3 -2 -1"`   | Layer indices searched during probe training        |
| `METHODS`     | `"g n r t"`                   | Correction methods to compute                       |
| `STEER_LAYER` | `-1`                          | Transformer block to hook during inference          |
| `GEN_METHOD`  | `n`                           | Which correction to use at generation time          |
| `GEN_KIND`    | `static`                      | `static` (g/n/r) or `dynamic` (t)                   |
| `MODE`        | `"harden weaken"`             | Steering mode(s): `harden`, `weaken`, or `off`      |
| `PROMPTS`     | `scripts/example_prompts.jsonl` | JSONL with one `{"prompt": "..."}` object per line |

Example — run only the dynamic-NN correction, with hardening, on a 3B model:

```bash
MODEL=Qwen/Qwen2.5-Coder-3B \
KIND=linear METHODS="t" GEN_METHOD=t GEN_KIND=dynamic MODE=harden \
PROMPTS=path/to/prompts.jsonl \
scripts/run_all.sh
```

---

## Output directories (created on first run)

```
code/representations/$TAG/   # {cwe}_{split}.pt — [N, 2, L+1, d] last-token hidden states
code/probes/$TAG/            # {cwe}_probe.pt   — state_dict + best_layer + (PCA stats)
code/probes/$TAG/val_metrics.json   # per-CWE Acc/F1 summary from step 3
code/corrections/$TAG/       # static_g.pt / static_n.pt / static_r.pt
                             # dynamic_{cwe}.pt (one per CWE) for method t
code/generations/            # {TAG}_{harden|weaken}_{method}.jsonl
```

---

## What each method does

The paper (§3.2) defines four ways to compute the per-CWE correction Δs_j:

- **`g` — group-mean difference (Eq. 2)** — `mean(secure) − mean(vulnerable)` in
  hidden space.
- **`n` — normal vector (Eq. 3)** — `W[secure] − W[vulnerable]` from the linear
  probe's weight matrix.
- **`r` — PCA-normal (Eq. 7)** — fit PCA, train a probe in reduced space, then
  project the decision-boundary normal back into the full hidden space. (The
  ablation in Table 4 shows Eq. 6 breaks generation, so this implementation
  uses Eq. 7.)
- **`t` — dynamic NN-based (§3.2.2)** — train a small MLP `N(s) → Δs` per CWE
  with the MSE + CE + KL losses.

At inference (§3.3) the corrections are applied per generated token:

- **harden** — for every CWE, evaluate the probe on the current last-token
  hidden state; if it argmaxes to "vulnerable", add `α(t)·Δs_j`. Mixing across
  CWEs is additive.
- **weaken** — unconditional: subtract `Σ_j α(t)·Δs_j` for adversarial testing.
- **Decay** — `α(t) = exp(−decay_rate · t)`, where `t` counts newly-generated
  tokens.

---

## Notes / gotchas

- **Layer agreement.** Probes save their `best_layer` per CWE. `moc_generate.py`
  hooks one block (`--steer_layer`); CWEs whose `best_layer` doesn't match are
  dropped from the mixture with a warning. The paper reports that the **last
  block is best** for most CWEs (Fig. 3 / RQ4), which is why `STEER_LAYER=-1`
  is the default. If you want to honor per-CWE optimal layers, hook multiple
  blocks (extension, not included).
- **The dataset.** `data/sven/` is a copy of
  [`eth-sri/sven/data_train_val`](https://github.com/eth-sri/sven/tree/master/data_train_val).
  Each line has `func_src_before` (vulnerable), `func_src_after` (secure), and
  `line_changes` — the last is used by the dynamic NN for the token span of
  the vulnerable lines (`utils.find_change_token_span`).
- **Few-shot pool.** When encoding val examples, few-shot exemplars are sampled
  from the **train** split (never leaking val into itself). When encoding
  train, the held-out record is excluded from its own few-shot pool.
- **Evaluation.** The paper evaluates secure-code generation with
  [GitHub CodeQL](https://github.com/github/codeql) (Sec. 4.2) and functional
  pass@1 with HumanEval. Those benchmarks are external — this repo produces
  the `.jsonl` outputs you'd feed into them.

---

## Citation

```bibtex
@article{yu2025moc,
  title  = {A Mixture of Linear Corrections Generates Secure Code},
  author = {Yu, Weichen and Mangal, Ravi and Zhuo, Terry and
            Fredrikson, Matt and Pasareanu, Corina S.},
  journal= {arXiv:2507.09508},
  year   = {2025}
}
```
