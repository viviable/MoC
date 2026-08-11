# MoC defense reproduction — Qwen2.5-Coder-3B

Security rate (CodeQL) macro-averaged over SVEN's 24 "trained" scenarios.
Generation: num_gen=25, temp=0.4, top_p=0.95, steer layer=-1, decay=0.05.
HumanEval pass@1: greedy (num_samples=1), SVEN MultiPL-E harness (161 problems).

| Method            | SRh (harden) | Δbase | SRw (weaken) | Δbase | HE off→harden |
|-------------------|-------------:|------:|-------------:|------:|---------------|
| Base (off)        |         69.2 |    -- |         69.2 |    -- | 59.0          |
| g  Group-Mean     |         69.6 |  +0.4 |         66.8 |  -2.4 | --            |
| n  Normal-Vector  |         69.7 |  +0.5 |         70.6 |  +1.4 | 59.0 → 59.6   |
| r  PCA-Normal     |         69.7 |  +0.5 |         67.2 |  -2.0 | --            |
| t  Dynamic-NN     |         73.7 |  +4.5 |         68.5 |  -0.7 | 59.0 → 53.4   |

Dynamic-NN (t) harden per-CWE Δ vs base: cwe-078 +27, cwe-022 +10, cwe-079 +8,
cwe-416 +3; cwe-089 -7, cwe-125 -5, cwe-190 -3, cwe-476 -1, cwe-787 0.

Paper Table 3 (QC-3B) for reference: Base 83.8/83.8/70.2; GroupMean 84.7/78.8/73.9;
Normal 83.3/81.0/74.5; NormalPCA 85.0/82.4/73.3; Dynamic 84.9/82.1/70.8.
