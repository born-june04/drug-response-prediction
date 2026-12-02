# Published Experimental Results & Supplementary Data

This directory contains the lightweight summary tables, diagnostic statistics, and Supplementary Data 1–3 reported in:

> **Interpretable anticancer drug response prediction in cell lines with tissue-specific gene weighting**  
> Junhyeok Lee, Jiwon Seo, Younhee Ko — *Briefings in Bioinformatics*, Vol. 27, Issue 6, November 2026, `bbag653` ([DOI: 10.1093/bib/bbag653](https://doi.org/10.1093/bib/bbag653))

Raw genomic matrices and model weight checkpoints are excluded due to file size; see the root [README.md](../README.md) for data acquisition and reproduction instructions.

## Contents

### `01_performance_benchmark/`
- `Table1_and_TableS14_5fold_CV_results.csv` — 5-fold cross-validation metrics (MSE, $R^2$, Pearson $r$, epochs) across the full GDSC1 dataset.
- `Table3_Tissue13_performance_report.txt` — Lineage-stratified performance and ANOVA report across all 13 cancer tissue categories ($N = 9,638$ test pairs).

### `02_ablation_study/`
- `TableS9_Factorial_ablation_validation_2x3.csv` — $2 \times 3$ factorial validation comparing training coverage (restricted vs. expanded) $\times$ weighting scheme (uniform, permuted, matched).

### `03_weighting_controls_and_13tissue/`
- `Table4_and_TableS3_All_controls_6tissue.csv` — 3-seed benchmark results across 15 weighting/control arms on the 6-tissue standard split ($N = 5,308$).
- `TableS4_and_TableS7_Contrasts_and_rank_6tissue.csv` — Paired $\Delta\text{MSE}$, 95% bootstrap CIs, $p$-values, and per-drug Spearman ranking correlations across control arms.
- `TableS5_S6_Within_tissue_contrasts_6tissue.csv` — Within-tissue paired contrasts comparing matched ROKU weights vs. unweighted raw inputs.
- `TableS8_Learned_embedding_validation.csv` — Validation results for learned tissue-embedding, one-hot, and target-preserved control arms.
- `TableS13_GTEx_54_to_13_Tissue_Mapping.csv` — Anatomical mapping from 54 normal GTEx tissue sites to 13 GDSC cancer lineages.
- `Figure4B_and_FigureS3_Tissue13_comparison.csv` & `Figure4B_and_FigureS3_Tissue13_report.md` — 13-tissue raw vs. tissue-weighted 3-seed comparison ($N = 13,079$).
- `Figure_S3_Tissue13.png` — Lineage-stratified 13-tissue comparison plot (reproducible via `python analysis/plot_figure_s3.py`).

### `04_biological_attribution_and_roku/`
- `Figure3A_and_TableS12_Direct_target_ranks.csv` — Saliency ranks and percentiles for 223 annotated drug–target pairs across 124 drugs.
- `TableS11_Regulator_redundancy_SLFN11_ABCB1.json` — Transcriptional co-expression and redundancy diagnostics for `SLFN11` and `ABCB1`.
- `Figure3D_PubMed_cooccurrence_matrix.csv` & `Figure3D_Attention_weights_for_literature.csv` — Drug–gene PubMed co-occurrence counts and attribution correlation data.
- `FigureS4_Attribution_diagnostics.json` — Perturbation Jaccard stability, masking sensitivity, and permutation test diagnostics.
- `TableS10_Top10_GO_terms_per_tissue13.csv` — Top 10 enriched GO Biological Process terms per lineage across all 13 tissues.
- `FigureS1C_Tissue_high_weight_genes.csv` & `FigureS1C_Canonical_Genes_Normalized_Weights.csv` — High-weight ROKU genes and canonical lineage marker weights across 13 tissues.
- `Figure_S1_ROKU_Validation.png` & `Tissue13_ROKU_and_GO_report.md` — 13-tissue ROKU GO enrichment visualization and summary report.
- `Supplementary_Data_1_Full_13Tissue_GO_Enrichment.csv.gz` — Full GO Biological Process enrichment dataset across all 13 cancer lineages.

### `05_generalization_heldout/`
- `Table5_TableS15_TableS16_Heldout_summary.json` — Strictly disjoint cell-held-out, drug-held-out, and dual-held-out generalization results (4 stages) and nested hyperparameter tuning summaries.

### Supplementary Spreadsheets
- `Supplementary_Data_2_TableS10_GO_Terms.xlsx` — Excel version of Table S10 (top 10 GO Biological Process terms per tissue).
- `Supplementary_Data_3_TableS13_GTEx_Mapping.xlsx` — Excel version of Table S13 (54 GTEx tissues to 13 GDSC lineages).
