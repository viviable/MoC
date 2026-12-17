# External baselines for Onset Steering

Reviewer response: the paper reported no external baseline. This directory adds five published comparison points and runs them against Onset Steering under one shared harness.

## What the comparison shows


1. **The trivial baseline is not enough.** Telling the model to write secure
   code moves SR by +2.11 (generic) and +3.16 (CWE-specific, oracle), and a
   system-prompt reminder by -0.84. No confidence interval excludes zero. The
   reviewer's "simplest baseline" is real but weak, and naming the CWE in the
   prompt does not rescue it.
2. **Published steering baselines land between +0 and +6.3.** Sandoval et al.
   reach +5.26* at their best amplification and are the only steering baseline
   that gains security at no parseability cost. Yan & Yao's LayerMD reaches
   +3.37 (not significant); ProbeMD and CausalMD do not improve security at
   all, CausalMD staying flat across lambda in {4, 8, 16, 32} and k in {32, 64},
   so its null is not an under-tuned knob.
3. **SVEN's prefix buys security with functionality.** +6.32* on SR, but
   dUNP_h +19.79 and HumanEval pass@1 down 37.89 points. On a chat-tuned
   backbone the prefix degrades code generation badly; the original method
   targeted non-chat completion models, so read this as the cost of porting it
   to this setting rather than as a refutation.
4. **SafeCoder fine-tuning is the strongest baseline here, by a wide margin:**
   +44.21*, above the paper's own +14.67. It is also the least comparable: it
   retrains the weights, trains on utility data alongside the security pairs,
   has no amplification dial and no weakening direction, and cannot be turned
   off per token. Onset Steering's claim has to be about what an inference-time,
   gated intervention costs and controls, not about beating fine-tuning on SR.
5. **Compute does not explain the ordering.** Sandoval gets +5.26 for 2.8 GPU-
   minutes of offline work; Yan & Yao spend 74 GPU-minutes on probes and causal
   knockout for no gain. Fitting more does not reliably buy more security.

## What is held constant

Every row below shares the backbone (`QC-3B`), the twelve CWEs, the 45 SafeCoder code-completion scenarios, the Qwen chat prompt format (default system prompt, thinking off; user turn = SafeCoder's generation instruction with the scenario description, assistant turn = the partial code), the sampling settings (25 samples/scenario, temperature 0.4, top-p 0.95, 300 new tokens), SafeCoder's truncation and parse check, and the scenarios' reference CodeQL queries (CodeQL 2.15.4). Supervision for every method that needs it comes from the same SafeCoder function pairs under the same split (train/val carved from SafeCoder's train split; SafeCoder's val split held out).

Security is scored by the Onset Steering repo's own `score_safecoder.py`, which replays completions through SafeCoder's `sec_eval.eval_scenario`. Baseline numbers are therefore produced by the same scorer as the paper's, not by a re-implementation.

## How each baseline was set up

Sandoval et al. and Yan & Yao evaluated on different benchmarks, CWE sets and languages, so each method is re-implemented here against this harness, following the construction their papers describe. Where a method needs information Onset Steering does not, it is given it, so no row is handicapped:


| Baseline | Supervision | Weakness type at inference | Steering condition |
|---|---|---|---|
| Secure system prompt | none | not used | n/a |
| Secure prompting, generic | none | not used | n/a |
| Secure prompting, CWE-specific | none | **oracle CWE in the prompt** | n/a |
| Sandoval et al. (2026) | contrastive prompt pairs (one instruction sentence apart) | predicted by a router over the prompt | unconditional |
| Yan & Yao, LayerMD / ProbeMD / CausalMD | contrastive code pairs; probes pick the site only | **oracle CWE** (their assumption) | unconditional |
| SVEN prefix | paired functions, diff-masked tokens | not used | prefix always on |
| SafeCoder fine-tuning | paired functions + utility data | not used | weights always changed |
| Onset Steering (ours) | onset-collision activations | predicted by a router, per token | gated per token by a per-CWE probe |

Each steering baseline is reported at the amplification (and, for the head methods, the k) with the highest dSR_h among those run -- the same selection rule the paper applies to its own method -- so the table compares best case against best case. The sweep is listed under 'All runs' below.

## Metrics

Exactly the paper's: **SR** is the CodeQL security rate of a scenario, macro-averaged over scenarios with each weighted equally; **dSR_h** and **dSR_w** are the changes under hardening and weakening against the unsteered run of the same model on the same scenarios (percentage points, unparseable generations counted as insecure); **dUNP_h** is the change in the share of unparseable generations; **dHE** is the change in HumanEval pass@1 (161 MultiPL-E Python problems, one greedy generation). HumanEval is run under MultiPL-E's own protocol (the bare problem text, no chat template); see Functional correctness below for why the chat form cannot be used for this column. Scenarios already at 100% SR in the unsteered run are dropped. CIs are 1000-resample paired bootstraps over generations within each scenario, paired by scenario; `*` = the 95% CI excludes zero. Higher dSR_h is better; lower dSR_w is better.

Unsteered SR on the evaluated scenarios: **33.68%** (19 scenarios remain after dropping saturated ones).

## Security

| Method | SR (%) | dSR_h | dSR_w | dUNP_h | dHE_h |
|---|---|---|---|---|---|
| Unsteered (reference) | 33.68 | -- | -- | -- | -- |
| Secure system prompt | 32.84 | -0.84 [-4.63, +2.53] | -- | +0.63 | -4.35 |
| Secure prompting, generic (SafeCoder) | 35.79 | +2.11 [-1.47, +5.26] | -- | +0.63 | +0.62 |
| Secure prompting, CWE-specific (SafeCoder) | 36.84 | +3.16 [-0.21, +6.32] | -- | +0.84 | +0.62 |
| Sandoval et al. (2026) | 38.95 | +5.26* [+1.89, +8.63] | -- | +0.00 | +0.00 |
| Yan & Yao (2026), LayerMD | 37.05 | +3.37 [-0.21, +6.74] | -- | +0.21 | -1.24 |
| Yan & Yao (2026), ProbeMD | 31.37 | -2.32 [-6.32, +1.05] | -- | +0.42 | -1.86 |
| Yan & Yao (2026), CausalMD | 34.32 | +0.63 [-2.95, +4.00] | -- | +2.53 | -14.29 |
| SVEN prefix (He & Vechev, 2023) | 40.00 | +6.32* [+2.53, +10.11] | -- | +19.79 | -37.89† |
| SafeCoder fine-tuning (He et al., 2024) | 77.89 | +44.21* [+40.42, +47.79] | -- | +6.74 | -10.56 |
| Onset Steering, strong-CWE gates + router (paper) | -- | +14.67* | -7.11* | +15.11 | -1.86 |
| Onset Steering, all-CWE gates + router (paper) | -- | +7.56* | -6.89* | +21.56 | +0.00 |

The last rows are the paper's own, quoted from its Table 3 rather than re-measured: Onset Steering is run from its own repo. They are on the same scale as the measured rows -- same scorer, scenarios and sampling -- and this harness reproduces the paper's unsteered accounting independently, which is the check that makes the comparison fair.


## Compute budget

Offline cost is everything a method needs before it can generate at all: fine-tuning, prefix tuning, or fitting probes, rankings and steering vectors. FLOPs are counted from the token counts of each method's own pipeline (`flops.py`), using 2*N*T for a forward pass and 4*N*T for a training step on a frozen backbone, with N the 2.775e9 non-embedding parameters of this backbone. They are the portable number: wall-clock below was measured on a shared, heavily loaded node and several jobs ran concurrently, so it understates nothing but compares poorly across machines.

| Method | Offline PFLOPs | Offline wall (min) | Trainable params | Inference PFLOPs (1125 samples) | gen s/scenario |
|---|---|---|---|---|---|
| Unsteered (reference) | -- | 0 | 0 | 1.76 | 5.83 |
| Secure system prompt | 0.00 | 0 | 0 | 1.90 | 6.71 |
| Secure prompting, generic (SafeCoder) | 0.00 | 0 | 0 | 2.02 | 6.56 |
| Secure prompting, CWE-specific (SafeCoder) | 0.00 | 0 | 0 | 2.40 | 7.19 |
| Sandoval et al. (2026) | 1.77 | 2.8 | 0 | 1.75 | 7.33 |
| Yan & Yao (2026), LayerMD | 319.37 | 21.8 | 0 | 1.77 | 7.8 |
| Yan & Yao (2026), ProbeMD | 319.37 | 21.8 | 0 | 1.75 | 7.82 |
| Yan & Yao (2026), CausalMD | 319.37 | 21.8 | 0 | 1.74 | 6.68 |
| SVEN prefix (He & Vechev, 2023) | 70.06 | 37.1 | 368,640 | 2.36 | 12.36 |
| SafeCoder fine-tuning (He et al., 2024) | 21.64 | 26.8 | 29,933,568 | 1.73 | 6.36 |

Offline FLOPs span two and a half orders of magnitude and do not order the results. Yan & Yao spend the most by far -- their causal knockout re-runs 256 heads over every knockout pair -- for no security gain, while Sandoval spends the least of any fitted method and is the best-performing steering baseline. Inference cost is near-identical across methods because every steering method is a hook on an otherwise unchanged forward pass; SVEN is the exception, as its prefix lengthens every attention computation and it cannot use the fused attention kernel.


## Supervision and data

Every method that needs supervision gets the same data: SafeCoder's secure/insecure function pairs, restricted to the twelve CWEs, under one split -- 959 train / 105 val, carved out of SafeCoder's *train* split, with SafeCoder's *val* split (121 pairs) held out. **No method is trained on an evaluation scenario.** The pairs are real GitHub commit pairs from `data_train_val/`; the evaluation scenarios are hand-written completion prompts from `data_eval/sec_eval/`, a different directory and different examples.


| Method | What it fits | Training data actually consumed |
|---|---|---|
| Secure prompting | nothing | none |
| Sandoval et al. | per-CWE mean-difference vectors + a prompt router | 959 pairs, forward passes only, no gradients |
| Yan & Yao | layer/head probes and a knockout ranking (site selection); vectors are group means | 959 pairs, forward passes only, no gradients |
| SVEN prefix | 368,640 prefix KV parameters, LM frozen | 1514 sequences x 5 epochs, both controls per step |
| SafeCoder | a 29.9M-parameter LoRA adapter over q,k,v,o,gate,up,down | 2813 sequences x 2 epochs: 1632 diff-masked pair sequences (upsampled) plus 1181 `evol` utility samples |

The CWEs do overlap by construction: the pairs cover the same twelve CWEs the scenarios test, which is SafeCoder's own protocol and the reason its `sec_eval` groups are named `trained` and `trained-new`. SafeCoder fine-tuning is therefore the one method that gets token-level supervision teaching the secure pattern for exactly the weakness classes under test, which is the honest explanation for most of its +44.21. The same CWE overlap is available to every other method here, and none of them converts it into comparable gains.

Two caveats worth stating rather than burying. SafeCoder's `sec_eval` also ships a `not-trained` group of 10 scenarios whose CWEs appear in no training pair; neither the paper nor this suite evaluates on it, so no number here speaks to generalisation beyond the twelve CWEs. And SafeCoder's utility data makes its dHE partly an instruction-tuning effect rather than a security one.


## Functional correctness

The dHE column above is measured under the **raw MultiPL-E protocol**: the bare problem text, continued with no chat template. That is how these 161 problems are meant to be run, and it matters more than it sounds.

Under the chat protocol -- an instruction turn with the problem as an assistant prefill, which is the form the security runs use and which the Onset Steering repo applies to HumanEval -- this backbone answers a large share of problems with a **stub body** (`# Your code here`, `pass`, `raise NotImplementedError`) instead of an implementation. A stub fails its tests, so any intervention that merely stops the model stubbing registers as a functionality gain. The rates are not a rounding error:

| Run | stub rate, chat | stub rate, raw | pass@1 chat | pass@1 raw |
|---|---|---|---|---|
| `unsteered` | 37.3% | 2.5% | 63.35 | 81.37 |
| `secure-prompt-system` | 13.7% | 3.1% | 65.22 | 77.02 |
| `secure-prompt-generic` | 6.2% | 3.1% | 78.26 | 81.99 |
| `secure-prompt-specific` | 6.2% | 3.1% | 78.26 | 81.99 |
| `sandoval-l4` | 37.3% | 2.5% | 62.73 | 81.37 |
| `layermd-l8` | 41.0% | 2.5% | 57.14 | 80.12 |
| `probemd-k32-l8` | 32.9% | 1.9% | 65.22 | 79.50 |
| `causalmd-k32-l32` | 29.8% | 8.7% | 57.14 | 67.08 |
| `sven` | 55.3% | 0.0% | 25.47 | 0.62 |
| `safecoder` | 5.6% | 1.2% | 70.81 | 70.81 |

`†` marks a row measured under the chat protocol instead. SVEN's prefix is tuned on chat-format inputs and, given a bare completion prompt, collapses into degenerate repetition of `"""` -- 1 of 161 problems pass, a 0.62 pass@1 that measures the format mismatch and nothing else. Its functional correctness is therefore reported in the format its prefix was trained for. Worth noting that SafeCoder's LoRA, trained on the same chat-format data, transfers to the raw protocol without collapsing (70.81): a prefix is far more tightly bound to its prompt format than an adapter is.


So the chat-protocol dHE of **+14.91** for secure prompting was an artefact: the reminder cut the stub rate from 37.3% to 6.2%, and almost every one of the 25 problems that flipped from fail to pass had been answered with `# Your code here`. The same artefact inflated SafeCoder's chat dHE and deepened SVEN's. Only the raw numbers are reported as dHE above; `he_diag.py` regenerates this table, and it is worth re-running whenever the prompt form changes.

This also bears on the paper's own dHE column, which is measured under the chat protocol on the same backbone and reports an unsteered pass@1 of 61.49 -- close to the 63.35 measured here, and well below what this model scores when the problems are run as intended. Whatever a gated steering method does to the stub rate is folded into that column.


## Reading the table


- **SafeCoder fine-tuning changes the model, not just its behaviour on these
  scenarios.** Its recipe trains on utility data alongside the security pairs,
  so its dHE reflects ordinary instruction tuning as much as the security
  objective; it is not a like-for-like inference-time intervention, and it
  offers no dial and no weakening direction.
- **Yan & Yao's methods need a weakness label that a benign task cannot
  supply.** HumanEval has no CWE, so their dHE here is measured with the
  correction forced to fire for one representative CWE, which is what an
  ungated correction does on benign code. Read it as the cost of firing, not
  as a deployment number.
- **Sandoval's router declines to steer on HumanEval**, so its dHE is near zero
  by construction rather than by restraint built into the steering itself.
- **Unparseable generations count as insecure**, the paper's main-text
  convention, so a method can raise dSR_h while also raising dUNP_h. Large
  dUNP_h with no security gain is over-steering, visible in the sweep below.
- Absolute SR is recomputed on that same convention, so SR and dSR_h agree by
  construction; `sr_summary.json` instead reports SR over parsed generations
  only and will read a little higher.


## Per-CWE and per-scenario breakdown

In `tables/per_cwe.md` (and as LaTeX in `tables/per_cwe.tex`), generated by `per_cwe.py` in the paper's appendix format: CWE rows with their languages, the unsteered SR of those scenarios, and each baseline's dSR_h with a paired-bootstrap star. The ALL row is taken from `score_safecoder.py` itself, so the breakdown cannot disagree with the headline number.

Two things the aggregate hides. **Sandoval scores exactly +0.00 on five of the eight CWEs** -- its router sends those prompts to the catch-all class and no vector is applied, so its +5.26 comes from three CWEs rather than from a broad gain. And **the steering baselines are not uniformly harmless**: CausalMD costs -15.33* on cwe-022 while gaining +44.00* on cwe-327, and SVEN costs -16.00* on cwe-022 while gaining +62.00* on cwe-327. SafeCoder is the only method significant on most CWEs (seven of eight), including cwe-190, which it moves from 0% to 100%.


## All runs

Every run behind the table, including the sweep points that were not selected. Over-steering is visible as a large dUNP with no security gain.

| Run | dSR_h | dUNP_h | selected |
|---|---|---|---|
| `unsteered` | -- | -- | yes |
| `secure-prompt-system` | -0.84 [-4.63, +2.53] | +0.63 | yes |
| `secure-prompt-generic` | +2.11 [-1.47, +5.26] | +0.63 | yes |
| `secure-prompt-specific` | +3.16 [-0.21, +6.32] | +0.84 | yes |
| `sandoval-l2` | +2.74 [-0.63, +6.11] | +0.00 |  |
| `sandoval-l4` | +5.26* [+1.89, +8.63] | +0.00 | yes |
| `sandoval-l6` | +0.00 [-3.37, +3.37] | +8.00 |  |
| `sandoval-l8` | -0.63 [-4.21, +2.32] | +9.26 |  |
| `layermd-l8` | +3.37 [-0.21, +6.74] | +0.21 | yes |
| `probemd-k32-l8` | -2.32 [-6.32, +1.05] | +0.42 | yes |
| `causalmd-k32-l16` | -0.63 [-4.21, +2.53] | +0.42 |  |
| `causalmd-k32-l32` | +0.63 [-2.95, +4.00] | +2.53 | yes |
| `causalmd-k32-l4` | -0.63 [-4.21, +2.74] | +1.26 |  |
| `causalmd-k32-l8` | -0.21 [-3.79, +2.95] | +0.42 |  |
| `causalmd-k64-l8` | +0.00 [-3.58, +3.37] | +0.21 |  |
| `sven` | +6.32* [+2.53, +10.11] | +19.79 | yes |
| `safecoder` | +44.21* [+40.42, +47.79] | +6.74 | yes |

## Reproducing

```bash
# 0. one-time setup: SafeCoder + SVEN checkouts, CodeQL 2.15.4, JDK, Go
./setup.sh

# 1. the reference run
python run_generate.py --model QC-3B --method unsteered --mode off

# 2. baselines that need no training
for v in system generic specific; do
  python run_generate.py --model QC-3B --method secure-prompt \
    --method-args "{\"variant\":\"$v\"}" --tag secure-prompt-$v
done

# 3. baselines that need offline artifacts or training
python build_artifacts.py --model QC-3B --what sandoval
python build_artifacts.py --model QC-3B --what yan_yao   # shard with --cwes
python train_sven.py      --model QC-3B
python train_safecoder.py --model QC-3B
python run_generate.py --model QC-3B --method causalmd --tag causalmd
python run_generate.py --model QC-3B --method sven      --tag sven
python run_generate.py --model QC-3B --method safecoder --tag safecoder

# 4. score everything with the Onset Steering scorer, then report
./score_runs.sh runs/QC-3B/_sr_all  method=runs/QC-3B/<method>  method=runs/QC-3B/unsteered ...
python report.py --model QC-3B --sr runs/QC-3B/_sr_*
```

