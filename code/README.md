# MoC — Mixture of Linear Corrections

Reference implementation of *"A Mixture of Linear Corrections Generates Secure
Code"* (Yu et al., 2025, arXiv:2507.09508). Code structure follows the
`reasoning_models_probing` repo: cache hidden states once, train cheap probes
offline, then apply the trained corrections via a forward hook at inference.

## Layout

```
code/
├── data/sven/              # SVEN paired data (cwe-022.jsonl, ...) for train/val
├── src/
│   ├── utils.py            # CWE descriptions, prompt builder, span extractor
│   ├── get_representation.py  # forward LLM, dump per-block last-token h.s.
│   ├── probe_model.py      # LinearProbe / MLPProbe / PCAReducer / DynamicNN
│   ├── train_probe.py      # per-CWE probe trainer (searches layers)
│   ├── test_probe.py       # per-CWE accuracy/F1 on val
│   ├── corrections.py      # g / n / r / t corrections (Sec. 3.2)
│   └── moc_generate.py     # inference-time hook + generation loop
├── scripts/                # one-liner shell wrappers
└── requirements.txt
```

## Pipeline

```bash
# 0. Install deps
pip install -r requirements.txt

# 1. Cache hidden states (both train and val splits, every layer)
MODEL=Qwen/Qwen2.5-Coder-7B scripts/get_representation.sh

# 2. Train linear probes per CWE (searches the last 8 blocks; pick best)
MODEL=Qwen2.5-Coder-7B KIND=linear scripts/train_probe.sh

# 3. Eval probes on the SVEN val split
MODEL=Qwen2.5-Coder-7B scripts/test_probe.sh

# 4. Compute correction vectors (pick one of g / n / r / t)
MODEL=Qwen2.5-Coder-7B METHOD=n scripts/compute_corrections.sh

# 5. Generate with steering. Use STEER_LAYER to match the layer the probes use.
PROMPTS=path/to/prompts.jsonl \
MODEL=Qwen/Qwen2.5-Coder-7B TAG=Qwen2.5-Coder-7B \
METHOD=n MODE=harden STEER_LAYER=-1 \
scripts/generate.sh
```

`prompts.jsonl` is one JSON object per line with at least a `"prompt"` field;
extra fields are passed through to the output for downstream CodeQL scoring.

## Notes

- **Layer for inference**: the probes save their `best_layer` per CWE. For
  `moc_generate.py` to apply them, they should agree (the paper picks the last
  block). If a CWE's probe disagrees, it's dropped from the mixture with a
  warning.
- **PCA variant (`--kind linear_pca`)**: implements Eq. 7 from the ablation
  table (project W' back to original space, then take the diff). Eq. 6 was
  shown to break generation.
- **Weakening mode** follows Sec. 3.3: unconditional, sums *negative*
  corrections, also decayed.
- **Decay**: `alpha(t) = exp(-decay_rate * t)` where `t` is the index of the
  newly generated token.
