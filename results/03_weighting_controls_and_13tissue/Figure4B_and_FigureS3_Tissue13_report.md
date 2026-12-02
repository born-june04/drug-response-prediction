# 13-Tissue Raw vs. Tissue-Weighted Evaluation Report

- **Generated**: 2026-10-05 15:02:28
- **Cohort**: 13 Tissues, 13,079 Test Pairs (`cid_atom_split_manifest.csv`)
- **Architecture**: SMILES Transformer + Concatenation-MLP (`TissueDrugModel`)
- **Training Setting**: Standard Retrained Benchmark Profile (AdamW lr=1e-4, weight_decay=1e-4, MSELoss, ReduceLROnPlateau factor=0.3 patience=3, batch=64, max_epochs=128, patience=10)
- **Seeds**: 42, 43, 44 (6 complete runs: 3 Raw, 3 Weighted)

> [!NOTE]
> This evaluation tests the exact causal effect of tissue weighting across all 13 GDSC/CCLE tissues under identical model architecture and training hyperparameters. The test cohort consists of 13,079 test observations (held separate from the original manuscript 9,638-row benchmark).

## Overall & Per-Tissue Comparison Table (Mean ± SD across 3 Seeds)

| Tissue | N Obs | Cells | Drugs | Raw MSE | Raw R² | Raw r | Weighted MSE | Weighted R² | Weighted r | ΔMSE (Raw - Wt) | % ΔMSE | ΔR² | Status |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **ALL** | 13,079 | 682 | 209 | 1.3111 ± 0.0067 | 0.8287 ± 0.0009 | 0.9107 ± 0.0006 | 1.3223 ± 0.0125 | 0.8272 ± 0.0016 | 0.9098 ± 0.0010 | -0.0111 | -0.85% | -0.0015 | Degraded |
| aero_digestive_tract | 965 | 52 | 191 | 1.2118 ± 0.0190 | 0.8468 ± 0.0024 | 0.9211 ± 0.0013 | 1.2441 ± 0.0167 | 0.8427 ± 0.0021 | 0.9191 ± 0.0012 | -0.0323 | -2.66% | -0.0041 | Degraded |
| blood | 2,265 | 111 | 209 | 1.4437 ± 0.0042 | 0.8053 ± 0.0006 | 0.8984 ± 0.0001 | 1.4266 ± 0.0143 | 0.8076 ± 0.0019 | 0.8994 ± 0.0012 | +0.0171 | +1.18% | +0.0023 | Improved |
| bone | 330 | 16 | 153 | 1.3669 ± 0.0283 | 0.8056 ± 0.0040 | 0.8979 ± 0.0020 | 1.5714 ± 0.1781 | 0.7765 ± 0.0253 | 0.8817 ± 0.0141 | -0.2045 | -14.96% | -0.0291 | Degraded |
| breast | 895 | 47 | 192 | 1.3181 ± 0.0207 | 0.8136 ± 0.0029 | 0.9041 ± 0.0011 | 1.2929 ± 0.0217 | 0.8171 ± 0.0031 | 0.9059 ± 0.0020 | +0.0253 | +1.92% | +0.0036 | Improved |
| digestive_system | 1,319 | 76 | 201 | 1.4069 ± 0.0146 | 0.8053 ± 0.0020 | 0.8984 ± 0.0009 | 1.3679 ± 0.0446 | 0.8107 ± 0.0062 | 0.9013 ± 0.0035 | +0.0390 | +2.77% | +0.0054 | Improved |
| kidney | 311 | 17 | 154 | 1.2049 ± 0.0298 | 0.8336 ± 0.0041 | 0.9135 ± 0.0023 | 1.2511 ± 0.0626 | 0.8272 ± 0.0086 | 0.9100 ± 0.0051 | -0.0461 | -3.83% | -0.0064 | Degraded |
| lung | 2,659 | 136 | 209 | 1.2972 ± 0.0252 | 0.8163 ± 0.0036 | 0.9037 ± 0.0020 | 1.3283 ± 0.0084 | 0.8119 ± 0.0012 | 0.9012 ± 0.0008 | -0.0311 | -2.40% | -0.0044 | Degraded |
| nervous_system | 1,102 | 53 | 206 | 1.2232 ± 0.0035 | 0.8332 ± 0.0005 | 0.9132 ± 0.0001 | 1.2398 ± 0.0198 | 0.8309 ± 0.0027 | 0.9123 ± 0.0014 | -0.0166 | -1.36% | -0.0023 | Degraded |
| pancreas | 508 | 28 | 165 | 1.0047 ± 0.0036 | 0.8742 ± 0.0004 | 0.9354 ± 0.0004 | 1.0466 ± 0.0492 | 0.8690 ± 0.0062 | 0.9329 ± 0.0032 | -0.0419 | -4.17% | -0.0052 | Degraded |
| skin | 740 | 37 | 192 | 1.2501 ± 0.0252 | 0.8416 ± 0.0032 | 0.9184 ± 0.0016 | 1.2296 ± 0.0099 | 0.8442 ± 0.0013 | 0.9197 ± 0.0007 | +0.0205 | +1.64% | +0.0026 | Improved |
| soft_tissue | 249 | 14 | 142 | 1.2093 ± 0.0227 | 0.8746 ± 0.0024 | 0.9361 ± 0.0014 | 1.2475 ± 0.0125 | 0.8706 ± 0.0013 | 0.9340 ± 0.0007 | -0.0381 | -3.15% | -0.0040 | Degraded |
| thyroid | 217 | 12 | 120 | 1.3466 ± 0.0204 | 0.8374 ± 0.0025 | 0.9158 ± 0.0016 | 1.3834 ± 0.0426 | 0.8330 ± 0.0051 | 0.9141 ± 0.0028 | -0.0368 | -2.73% | -0.0044 | Degraded |
| urogenital_system | 1,519 | 83 | 191 | 1.3310 ± 0.0070 | 0.8339 ± 0.0009 | 0.9133 ± 0.0005 | 1.3444 ± 0.0160 | 0.8323 ± 0.0020 | 0.9125 ± 0.0012 | -0.0135 | -1.01% | -0.0017 | Degraded |

## Summary of Tissue-Level Patterns

- **Improved Tissues (4/13)**: blood, breast, digestive_system, skin
- **Neutral / Minimal Difference Tissues (0/13)**: None
- **Degraded Tissues (9/13)**: aero_digestive_tract, bone, kidney, lung, nervous_system, pancreas, soft_tissue, thyroid, urogenital_system