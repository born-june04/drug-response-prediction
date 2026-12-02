# Interpretable Anticancer Drug Response Prediction in Cell Lines with Tissue-Specific Gene Weighting

Official implementation and published summary results for:

> **Interpretable anticancer drug response prediction in cell lines with tissue-specific gene weighting**  
> Junhyeok Lee, Jiwon Seo, Younhee Ko  
> *Briefings in Bioinformatics*, Volume 27, Issue 6, November 2026, `bbag653`  
> DOI: [10.1093/bib/bbag653](https://doi.org/10.1093/bib/bbag653)

---

## Overview

We present a tissue-aware pharmacogenomic framework for predicting anticancer drug response ($\ln\text{IC}_{50}$) across cancer cell lines while preserving biological interpretability:

1. **ROKU Tissue-Specific Gene Weighting:** Computes lineage-preferential gene weights from normal tissue profiles (GTEx, 54 anatomical sites mapped to 13 GDSC cancer lineages) using ROKU, suppressing ubiquitous housekeeping background while emphasizing tissue-specific expression programs.
2. **Genomic Tokenization ($K = 16$):** Encodes 35,830-dimensional genomic profiles (17,915 ROKU-weighted expression + 17,915 somatic mutation features) via `35830 → 512 → 16 × 256` into 16 learned genomic tokens.
3. **SMILES Transformer & Cross-Attention Fusion:** Processes drug SMILES strings with a 4-layer Transformer encoder (2 blocks × 2 layers, hidden/FFN dim 256, 4 attention heads, GELU) and fuses drug queries with the 16 genomic tokens via multi-head cross-attention ($d=256, h=4$).

---

## Paper Table & Figure → Code Mapping

| Paper Item | Description | Source Code | Published Summary Table / Data |
| :--- | :--- | :--- | :--- |
| **Table 1, Fig. 2, Table S14** | Primary GDSC1 benchmark (114,215 pairs, 181 drugs, 682 cell lines) & 5-fold CV | `src/models/dp_bert.py`, `src/training/train_ddp.py`, `scripts/train_dp_bert.sh` | `results/01_performance_benchmark/Table1_and_TableS14_5fold_CV_results.csv` |
| **Table 1 (Baselines)** | Ridge Regression, Simple MLP, WGRMF, GraphDRP on identical splits | `baselines/train_{ridge,mlp,wgrmf,graphdrp}.py`, `baselines/run_baselines.sh` | `results/01_performance_benchmark/` |
| **Table 2, Table S9** | 4-stage cumulative ablation & 2×3 factorial validation | `src/models/ablation_model.py`, `experiments/stage_runner.py` | `results/02_ablation_study/TableS9_Factorial_ablation_validation_2x3.csv` |
| **Table 3** | 13-tissue performance breakdown & ANOVA | `analysis/tissue_anova.py` | `results/01_performance_benchmark/Table3_Tissue13_performance_report.txt` |
| **Table 4, Tables S3–S7** | 6-tissue weighting controls, within-tissue bootstrap contrasts & within-drug Spearman ranking | `experiments/controls_6tissue.py`, `analysis/within_tissue_contrasts.py`, `analysis/clinical_significance.py`, `scripts/run_all_controls.sh` | `results/03_weighting_controls_and_13tissue/Table4_and_TableS3_*`, `TableS4_and_TableS7_*`, `TableS5_S6_*` |
| **Table S8** | Learned tissue embedding, one-hot & target-preserved controls | `experiments/controls_multiseed_embeddings.py` | `results/03_weighting_controls_and_13tissue/TableS8_Learned_embedding_validation.csv` |
| **Fig. 4B, Fig. S3, Table S13** | 13-tissue raw vs. ROKU-weighted 3-seed comparison & GTEx 54→13 mapping | `experiments/controls_13tissue.py`, `analysis/plot_figure_s3.py`, `scripts/run_controls_13tissue.sh` | `results/03_weighting_controls_and_13tissue/Figure4B_and_FigureS3_*`, `TableS13_*` |
| **Fig. 3A, Table S12, Fig. S4** | Input-gradient saliency, direct target recovery, MoA clustering, perturbation Jaccard & masking faithfulness | `analysis/attribution_and_faithfulness.py` | `results/04_biological_attribution_and_roku/Figure3A_and_TableS12_*`, `FigureS4_*` |
| **Table S11** | `SLFN11` and `ABCB1` within-tissue transcriptional redundancy | `analysis/regulator_redundancy.py` | `results/04_biological_attribution_and_roku/TableS11_Regulator_redundancy_SLFN11_ABCB1.json` |
| **Fig. 3D** | PubMed drug–gene co-occurrence vs. attribution correlation | `analysis/literature_mining.py` | `results/04_biological_attribution_and_roku/Figure3D_*` |
| **Fig. S1, Table S10, Supp. Data 1–2** | 13-tissue ROKU weight GO Biological Process enrichment | `analysis/roku_go_enrichment_13tissue.py`, `analysis/attribution_go_enrichment_13tissue.py` | `results/04_biological_attribution_and_roku/TableS10_*`, `Supplementary_Data_1_*`, `Figure_S1_ROKU_Validation.png` |
| **Table 5, Tables S15–S16** | Cell-held-out, drug-held-out & dual-held-out 3-seed generalization + nested hyperparameter tuning | `experiments/heldout_splits.py`, `experiments/heldout_pipeline.py`, `experiments/heldout_multiseed.py`, `experiments/heldout_nested_tuning.py` | `results/05_generalization_heldout/Table5_TableS15_TableS16_Heldout_summary.json` |

---

## Repository Structure

```text
drug-response-prediction/
├── README.md
├── requirements.txt
├── data_information.txt               # Input table schemas & public data sources
│
├── src/                               # Core model architecture, data pipeline & DDP training
│   ├── models/
│   │   ├── dp_bert.py                 # Primary DP_BERT model (SMILES Transformer + K=16 tokens + MCA)
│   │   ├── cross_attention.py         # Multi-head cross-attention module (MCA)
│   │   └── ablation_model.py          # Unified 4-stage TissueDrugModel (ablation, controls & held-out)
│   ├── data/
│   │   ├── prepare_data.py            # Merge GDSC1/CCLE/ROKU CSVs into data/input_data.pkl
│   │   ├── dataset.py                 # CustomDataset & SMILES character Vocab
│   │   ├── roku_weighting.py          # Row-wise nonzero min-max ROKU weight normalization
│   │   └── expand_smiles.py           # PubChem canonical SMILES lookup utility
│   ├── training/
│   │   ├── train_ddp.py               # Distributed training entry point
│   │   ├── trainer.py                 # DDP Trainer (AdamW, Huber/MSE loss, cosine warmup)
│   │   ├── config.py                  # Hyperparameter CLI definitions
│   │   ├── builders.py                # Model, optimizer, loss & scheduler builders
│   │   ├── utils.py                   # CosineAnnealingWarmupRestarts & logging utilities
│   │   └── analyze_samples.py         # Per-sample test error analysis
│   └── smiles/
│       └── classification_input.csv   # Canonical SMILES lookup table (210 compounds)
│
├── baselines/                         # Table 1 benchmark baselines
│   ├── data_loader.py                 # Shared split & feature loader
│   ├── train_ridge.py                 # Ridge Regression
│   ├── train_mlp.py                   # Simple MLP
│   ├── train_wgrmf.py                 # WGRMF
│   ├── train_graphdrp.py              # GraphDRP
│   ├── evaluate_all.py                # Aggregate comparison metrics
│   └── run_baselines.sh               # Run all 4 Table 1 baselines
│
├── experiments/                       # Ablation, weighting controls & held-out evaluation suites
│   ├── stage_runner.py                # Single-device 4-stage ablation trainer & evaluator
│   ├── controls_6tissue.py            # 6-tissue causal weighting & control suite
│   ├── controls_multiseed_embeddings.py  # Learned tissue embedding & target-preserved controls
│   ├── controls_13tissue.py           # 13-tissue raw vs. tissue-weighted 3-seed comparison
│   ├── heldout_splits.py              # Cell-, drug-, and dual-held-out split generator
│   ├── heldout_pipeline.py            # 4-stage sequential held-out evaluation (seed 42)
│   ├── heldout_multiseed.py           # 3-seed held-out replication
│   └── heldout_nested_tuning.py       # Nested inner-val hyperparameter tuning
│
├── analysis/                          # Interpretability, GO enrichment, stats & plotting
│   ├── attribution_and_faithfulness.py  # Saliency, target ranks, MoA clustering, Jaccard & masking
│   ├── regulator_redundancy.py        # SLFN11 & ABCB1 within-tissue co-expression analysis
│   ├── roku_go_enrichment_13tissue.py # 13-tissue ROKU GO enrichment & Figure S1
│   ├── attribution_go_enrichment_13tissue.py  # 13-tissue saliency GO enrichment
│   ├── within_tissue_contrasts.py     # Within-tissue paired bootstrap contrasts
│   ├── clinical_significance.py       # Headroom, within-drug Spearman ranking & AUROC
│   ├── literature_mining.py           # PubMed drug-gene co-occurrence correlation
│   ├── tissue_anova.py                # 13-tissue ANOVA & Tukey HSD tests
│   └── plot_figure_s3.py              # Reproduces Figure S3 directly from results/
│
├── scripts/                           # Shell runners for training & experiment suites
│   ├── train_dp_bert.sh
│   ├── load_profile.sh
│   ├── run_all_controls.sh
│   ├── run_controls_13tissue.sh
│   ├── run_heldout_multiseed.sh
│   ├── run_nested_tuning.sh
│   ├── run_clinical_analysis.sh
│   └── run_go_enrichment.sh
│
└── results/                           # Published summary tables & Supplementary Data 1-3 (~2.9 MB)
    ├── README.md
    ├── 01_performance_benchmark/
    ├── 02_ablation_study/
    ├── 03_weighting_controls_and_13tissue/
    ├── 04_biological_attribution_and_roku/
    ├── 05_generalization_heldout/
    ├── Supplementary_Data_2_TableS10_GO_Terms.xlsx
    └── Supplementary_Data_3_TableS13_GTEx_Mapping.xlsx
```

---

## Installation

```bash
git clone https://github.com/born-june04/drug-response-prediction.git
cd drug-response-prediction
pip install -r requirements.txt
```

---

## Data Availability & Preparation

Large raw/processed genomic matrices and trained model weights (`.pt` checkpoints) are excluded from this repository. All underlying datasets are publicly available:

- **Drug sensitivity ($\ln\text{IC}_{50}$):** [Genomics of Drug Sensitivity in Cancer (GDSC1)](https://www.cancerrxgene.org/)
- **Cancer cell-line expression & mutation:** [Cancer Cell Line Encyclopedia (CCLE) / DepMap](https://depmap.org/portal/)
- **Normal tissue reference profiles (54 sites):** [GTEx Portal](https://gtexportal.org/) (anatomical mapping to 13 GDSC lineages is provided in `results/03_weighting_controls_and_13tissue/TableS13_GTEx_54_to_13_Tissue_Mapping.csv`)
- **GO Biological Process annotations:** Enrichr `GO_Biological_Process_2023.gmt`

Place prepared input CSVs under `data/` (see `data_information.txt` for expected columns), then generate the training dataset pickle:

```bash
python src/data/prepare_data.py
```

---

## Quick Start & Reproduction

### 1. Train Primary Model (`DP_BERT`)
```bash
bash scripts/train_dp_bert.sh
```

### 2. Train & Evaluate Table 1 Baselines
```bash
bash baselines/run_baselines.sh
```

### 3. Run Weighting Controls & 13-Tissue Comparison
```bash
# 6-tissue weighting & control arms (Table 4, Tables S3-S7)
./scripts/run_all_controls.sh retrained

# 13-tissue raw vs. tissue-weighted 3-seed benchmark (Fig. 4B, Fig. S3)
./scripts/run_controls_13tissue.sh

# Reproduce Figure S3 directly from published summary CSV (no raw data needed)
python analysis/plot_figure_s3.py
```

### 4. Run Identity-Held-Out Generalization & Nested Tuning (Table 5, Tables S15–S16)
```bash
python experiments/heldout_splits.py --input-csv data/input_data.csv --out-dir outputs/heldout/splits
python experiments/heldout_pipeline.py --exp-dir outputs/heldout --data-dir data
./scripts/run_heldout_multiseed.sh
./scripts/run_nested_tuning.sh
```

### 5. Run Biological Interpretability & Enrichment Analyses (Fig. 3, Fig. S1, Fig. S4, Tables S10–S12)
```bash
# Direct target recovery, MoA clustering, perturbation stability & masking faithfulness
python analysis/attribution_and_faithfulness.py --checkpoint weights/cross_attention_best.pt

# SLFN11 & ABCB1 within-tissue transcriptional redundancy (Table S11)
python analysis/regulator_redundancy.py --raw-expression data/raw_expression.csv --manifest data/gtex_baseline_split_manifest.csv

# 13-tissue ROKU GO enrichment & Figure S1 (Table S10, Supp. Data 1)
python analysis/roku_go_enrichment_13tissue.py \
  --features-json data/features.json \
  --roku-54sites-csv data/gtex_roku_output_54sites.csv \
  --gmt data/GO_Biological_Process_2023.gmt

# PubMed drug-gene co-occurrence validation (requires your own NCBI email/API key)
export PUBMED_API_KEY="your_ncbi_api_key"
python analysis/literature_mining.py --email your.email@institution.edu
```

---

## Key Published Results

### Table 1: Pair-Level (Transductive) Benchmark on GDSC1

| Method | $R^2$ | Pearson $r$ | MSE |
| :--- | :---: | :---: | :---: |
| Ridge Regression | 0.111 | 0.346 | 6.296 |
| Simple MLP | 0.301 | 0.556 | 4.955 |
| WGRMF | 0.778 | 0.889 | 1.572 |
| GraphDRP | 0.815 | 0.904 | 1.311 |
| **Ours (ROKU + Gene Tokens + Cross-Attention)** | **0.947** | **0.977** | **0.406** |

### Table 5: Identity-Held-Out Generalization (3-Seed Mean ± SD)

| Evaluation Split | $R^2$ | Pearson $r$ | MSE |
| :--- | :---: | :---: | :---: |
| Cell-held-out | $0.7628 \pm 0.0010$ | $0.8751$ | $1.7886$ |
| Drug-held-out | $0.0645 \pm 0.0270$ | $0.3222$ | $8.7731$ |
| Dual-held-out | $-0.0059 \pm 0.1308$ | $0.1715$ | $9.5239$ |

See [`results/README.md`](results/README.md) for the complete index of summary tables and Supplementary Data 1–3.

---

## Citation

```bibtex
@article{lee2026interpretable,
  title={Interpretable anticancer drug response prediction in cell lines with tissue-specific gene weighting},
  author={Lee, Junhyeok and Seo, Jiwon and Ko, Younhee},
  journal={Briefings in Bioinformatics},
  volume={27},
  number={6},
  pages={bbag653},
  year={2026},
  month={November},
  publisher={Oxford University Press},
  doi={10.1093/bib/bbag653}
}
```

## License

MIT License.

## Contact

- **Younhee Ko** (Corresponding Author): younko@hufs.ac.kr
- **Junhyeok Lee**: june0604@uw.edu
