# 13-Tissue ROKU Weight High/Low GO Enrichment and Figure S1 Report

## 1. Summary

This report summarizes Gene Ontology (GO) Biological Process overrepresentation analysis across all **13 GDSC cancer lineages** using GTEx-derived ROKU tissue-specificity weights:
1. **13-Tissue High-Weight Enrichment**: Top 200 positive outlier genes per tissue yield statistically significant enrichment for lineage-authentic physiological processes across all 13 tissues.
2. **Traceable Empirical Statistics**: Complete results are provided in `TableS10_Top10_GO_terms_per_tissue13.csv` and `Supplementary_Data_1_Full_13Tissue_GO_Enrichment.csv.gz`, visualized in `Figure_S1_ROKU_Validation.png`.

## 2. Top Enriched Biological Processes for High-Weight Genes Across 13 Tissues

| Tissue | GTEx Mapped Site | Top Enriched Biological Process | Overlap ($k/K$) | Fold Enrichment | $p$-value | FDR $q$ (within) |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: |
| **aero_digestive_tract** | `Esophagus...Mucosa` | Epidermis Development (GO:0008544) | 19/82 | 19.0 | 1.48e-19 | 7.87e-16 |
| **blood** | `Whole.Blood` | Inflammatory Response (GO:0006954) | 19/229 | 6.5 | 9.83e-11 | 4.57e-07 |
| **bone** | `Muscle...Skeletal` | Muscle Contraction (GO:0006936) | 29/91 | 25.6 | 1.25e-33 | 6.64e-30 |
| **breast** | `Breast...Mammary.Tissue` | Regulation Of Angiogenesis (GO:0045765) | 15/196 | 6.1 | 2.59e-08 | 1.37e-04 |
| **digestive_system** | `Colon...Sigmoid` | Muscle Contraction (GO:0006936) | 14/91 | 12.3 | 5.89e-12 | 3.13e-08 |
| **kidney** | `Kidney...Cortex` | Sodium Ion Homeostasis (GO:0055078) | 5/25 | 16.3 | 1.13e-05 | 2.35e-02 |
| **lung** | `Lung` | Antigen Processing And Presentation Of Exogenous Peptide Antigen (GO:0002478) | 12/29 | 31.5 | 7.67e-16 | 4.07e-12 |
| **nervous_system** | `Brain...Cortex` | Signal Release From Synapse (GO:0099643) | 9/37 | 19.6 | 5.12e-10 | 1.83e-06 |
| **pancreas** | `Pancreas` | Proteolysis (GO:0006508) | 20/317 | 5.2 | 1.69e-09 | 8.99e-06 |
| **skin** | `Skin...Sun.Exposed..Lower.leg.` | Epidermis Development (GO:0008544) | 28/82 | 28.9 | 3.54e-34 | 1.88e-30 |
| **soft_tissue** | `Cells...Cultured.fibroblasts` | Extracellular Matrix Organization (GO:0030198) | 17/168 | 7.7 | 7.59e-11 | 4.02e-07 |
| **thyroid** | `Thyroid` | Thyroid Hormone Generation (GO:0006590) | 7/10 | 56.9 | 4.40e-12 | 2.34e-08 |
| **urogenital_system** | `Prostate` | Intermediate Filament Organization (GO:0045109) | 8/65 | 10.2 | 1.08e-06 | 5.76e-03 |


## 3. Detailed Per-Tissue Top Enriched Terms (Table S10)

### Aero Digestive Tract (`Esophagus...Mucosa`)

| Rank | GO Term | Overlap | Fold | $p$-value | $q$-value | Key Genes |
| :---: | :--- | :---: | :---: | :---: | :---: | :--- |
| 1 | Epidermis Development (GO:0008544) | 19/82 | 19.0 | 1.48e-19 | 7.87e-16 | `CRABP2, DSP, EMP1, EVPL, FABP5, GJB5` |
| 2 | Keratinocyte Differentiation (GO:0030216) | 14/41 | 28.1 | 2.37e-17 | 5.36e-14 | `ANXA1, CSTA, DSP, EPHA2, EVPL, IVL` |
| 3 | Epidermal Cell Differentiation (GO:0009913) | 15/52 | 23.7 | 3.03e-17 | 5.36e-14 | `ANXA1, CSTA, DSP, EPHA2, EVPL, IVL` |
| 4 | Skin Development (GO:0043588) | 15/67 | 18.4 | 2.00e-15 | 2.65e-12 | `ANXA1, CSTA, DHCR24, DSP, EPHA2, EVPL` |
| 5 | Peptide Cross-Linking (GO:0018149) | 11/26 | 34.8 | 4.09e-15 | 4.34e-12 | `ANXA1, CSTA, DSP, EVPL, IVL, PI3` |
| 6 | Intermediate Filament Organization (GO:0045109) | 13/65 | 16.4 | 7.57e-13 | 6.69e-10 | `DES, DSP, KRT13, KRT14, KRT15, KRT16` |
| 7 | Epithelium Development (GO:0060429) | 13/151 | 7.1 | 3.75e-08 | 2.84e-05 | `EHF, KRT13, KRT14, KRT15, KRT16, KRT19` |
| 8 | Epithelial Cell Differentiation (GO:0030855) | 12/127 | 7.8 | 4.53e-08 | 3.01e-05 | `ANXA1, EHF, KRT13, KRT14, KRT15, KRT16` |
| 9 | Negative Regulation Of Peptidase Activity (GO:0010466) | 8/57 | 11.5 | 4.04e-07 | 2.38e-04 | `CSTA, CSTB, ECM1, SERPINB1, SERPINB13, SERPINB3` |
| 10 | Cell-Cell Junction Assembly (GO:0007043) | 8/71 | 9.3 | 2.25e-06 | 1.19e-03 | `CD9, CDH1, CTNND1, GJB2, GJB6, JUP` |


### Blood (`Whole.Blood`)

| Rank | GO Term | Overlap | Fold | $p$-value | $q$-value | Key Genes |
| :---: | :--- | :---: | :---: | :---: | :---: | :--- |
| 1 | Inflammatory Response (GO:0006954) | 19/229 | 6.5 | 9.83e-11 | 4.57e-07 | `ADAM8, ADGRE5, AIF1, C5AR1, CCL5, CD14` |
| 2 | Defense Response To Bacterium (GO:0042742) | 17/183 | 7.3 | 1.72e-10 | 4.57e-07 | `CEBPB, CFP, DEFA3, FCER1G, FGR, HLA-A` |
| 3 | Positive Regulation Of Cytokine Production (GO:0001819) | 20/308 | 5.1 | 2.37e-09 | 4.19e-06 | `AIF1, CD14, CEBPB, CYBA, FCER1G, FCN1` |
| 4 | Cellular Defense Response (GO:0006968) | 8/46 | 13.6 | 1.03e-07 | 1.36e-04 | `C5AR1, CXCR2, LSP1, MNDA, NCF1, NCF2` |
| 5 | Neutrophil Chemotaxis (GO:0030593) | 9/66 | 10.7 | 1.44e-07 | 1.53e-04 | `CCL5, CXCR1, CXCR2, FCER1G, ITGB2, JAML` |
| 6 | Granulocyte Chemotaxis (GO:0071621) | 9/69 | 10.2 | 2.13e-07 | 1.82e-04 | `CCL5, CXCR1, CXCR2, FCER1G, ITGB2, JAML` |
| 7 | Regulation Of Inflammatory Response (GO:0050727) | 15/231 | 5.1 | 2.63e-07 | 1.82e-04 | `ALOX5, BCL6, CCL5, FFAR2, GPSM3, HCK` |
| 8 | Neutrophil Migration (GO:1990266) | 9/71 | 9.9 | 2.74e-07 | 1.82e-04 | `CCL5, CXCR1, CXCR2, FCER1G, ITGB2, JAML` |
| 9 | Defense Response To Gram-positive Bacterium (GO:0050830) | 9/72 | 9.8 | 3.10e-07 | 1.83e-04 | `DEFA3, FGR, HLA-A, HLA-E, LYZ, MYD88` |
| 10 | Positive Regulation Of Response To External Stimulus (GO:0032103) | 12/151 | 6.2 | 5.10e-07 | 2.71e-04 | `ADAM8, AIF1, CCL5, CYBA, GPSM3, LCP1` |


### Bone (`Muscle...Skeletal`)

| Rank | GO Term | Overlap | Fold | $p$-value | $q$-value | Key Genes |
| :---: | :--- | :---: | :---: | :---: | :---: | :--- |
| 1 | Muscle Contraction (GO:0006936) | 29/91 | 25.6 | 1.25e-33 | 6.64e-30 | `ALDOA, ANKRD2, CASQ2, CKMT2, CRYAB, DES` |
| 2 | Myofibril Assembly (GO:0030239) | 21/46 | 36.6 | 1.52e-28 | 3.07e-25 | `ACTN2, CAPN3, CASQ1, CSRP3, FLNC, KLHL41` |
| 3 | Striated Muscle Contraction (GO:0006941) | 22/54 | 32.7 | 1.73e-28 | 3.07e-25 | `ATP1A2, CASQ2, CSRP3, JSRP1, KLHL41, LMOD3` |
| 4 | Sarcomere Organization (GO:0045214) | 16/29 | 44.3 | 9.70e-24 | 1.29e-20 | `CAPN3, CASQ1, CSRP3, FLNC, LMOD2, MYH7` |
| 5 | Actomyosin Structure Organization (GO:0031032) | 20/77 | 20.8 | 2.08e-21 | 2.21e-18 | `ACTN2, CAPN3, CASQ1, CSRP3, FLNC, KLHL41` |
| 6 | Skeletal Muscle Contraction (GO:0003009) | 10/18 | 44.6 | 2.77e-15 | 2.45e-12 | `JSRP1, MYH7, STAC3, TCAP, TNNC1, TNNC2` |
| 7 | Regulation Of Muscle Contraction (GO:0006937) | 11/29 | 30.4 | 2.31e-14 | 1.75e-11 | `ATP1A2, CACNG1, MYL2, MYL3, MYLK2, TNNC1` |
| 8 | Heart Contraction (GO:0060047) | 12/39 | 24.7 | 2.77e-14 | 1.83e-11 | `ATP1A2, CASQ2, CSRP3, MYH7, MYL2, MYL3` |
| 9 | Skeletal Muscle Tissue Development (GO:0007519) | 11/39 | 22.6 | 1.01e-12 | 5.93e-10 | `CSRP3, KLHL40, KLHL41, LMOD3, MYF6, MYL6B` |
| 10 | Cardiac Muscle Contraction (GO:0060048) | 10/32 | 25.1 | 3.52e-12 | 1.87e-09 | `CASQ2, CSRP3, MYH7, MYL2, MYL3, MYLK2` |


### Breast (`Breast...Mammary.Tissue`)

| Rank | GO Term | Overlap | Fold | $p$-value | $q$-value | Key Genes |
| :---: | :--- | :---: | :---: | :---: | :---: | :--- |
| 1 | Regulation Of Angiogenesis (GO:0045765) | 15/196 | 6.1 | 2.59e-08 | 1.37e-04 | `ANGPTL4, ANXA3, BTG1, CDH5, CLDN5, DCN` |
| 2 | Regulation Of Inflammatory Response (GO:0050727) | 15/231 | 5.2 | 2.26e-07 | 6.00e-04 | `ADIPOQ, AGTR1, BCL6, CDH5, CEBPA, CX3CL1` |
| 3 | Epithelium Development (GO:0060429) | 12/151 | 6.3 | 4.51e-07 | 7.40e-04 | `CNN3, ERRFI1, KDR, KRT14, KRT15, KRT17` |
| 4 | Positive Regulation Of Vasculature Development (GO:1904018) | 10/101 | 7.9 | 5.58e-07 | 7.40e-04 | `ANGPTL4, ANXA3, BTG1, CDH5, ETS1, KDR` |
| 5 | Vasculature Development (GO:0001944) | 5/16 | 24.8 | 1.17e-06 | 1.04e-03 | `CDH5, ERRFI1, NOTCH4, PDGFRB, SOX18` |
| 6 | Regulation Of Cell Migration (GO:0030334) | 19/417 | 3.6 | 1.31e-06 | 1.04e-03 | `ADIPOQ, ADRA2A, CDH5, CLDN5, CX3CL1, CXCL12` |
| 7 | Triglyceride Homeostasis (GO:0070328) | 6/29 | 16.4 | 1.37e-06 | 1.04e-03 | `ANGPTL4, DGAT2, GPIHBP1, MLXIPL, NR1H3, SCARB1` |
| 8 | Regulation Of Macrophage Derived Foam Cell Differentiation (GO:0010743) | 6/30 | 15.9 | 1.70e-06 | 1.10e-03 | `ADIPOQ, AGTR1, CD36, NR1H3, PLA2G2A, PPARG` |
| 9 | Positive Regulation Of Angiogenesis (GO:0045766) | 10/115 | 6.9 | 1.86e-06 | 1.10e-03 | `ANGPTL4, ANXA3, BTG1, CDH5, ETS1, KDR` |
| 10 | Vasculogenesis (GO:0001570) | 6/32 | 14.9 | 2.54e-06 | 1.31e-03 | `KDR, PDGFRB, RAMP2, SOX17, SOX18, TGFBR3` |


### Digestive System (`Colon...Sigmoid`)

| Rank | GO Term | Overlap | Fold | $p$-value | $q$-value | Key Genes |
| :---: | :--- | :---: | :---: | :---: | :---: | :--- |
| 1 | Muscle Contraction (GO:0006936) | 14/91 | 12.3 | 5.89e-12 | 3.13e-08 | `CACNA1H, CASQ2, DES, LMOD1, MYH11, MYL6` |
| 2 | Circulatory System Development (GO:0072359) | 11/127 | 7.0 | 5.19e-07 | 1.38e-03 | `ECE1, FN1, FOXF1, HAND1, HAND2, NXN` |
| 3 | Regulation Of Blood Circulation (GO:1903522) | 6/33 | 14.6 | 2.87e-06 | 5.08e-03 | `CACNA1H, DES, DMPK, ECE1, PLN, TPM1` |
| 4 | Actomyosin Structure Organization (GO:0031032) | 8/77 | 8.3 | 4.99e-06 | 6.07e-03 | `CSRP1, FLNC, LMOD1, MYH11, MYL9, PGM5` |
| 5 | Muscle Organ Development (GO:0007517) | 7/56 | 10.0 | 5.72e-06 | 6.07e-03 | `CACNA1H, DES, FHL1, SGCA, SMTN, SPEG` |
| 6 | Actin Filament Organization (GO:0007015) | 10/143 | 5.6 | 1.19e-05 | 1.05e-02 | `ACTN1, CNN1, CNN3, DSTN, FLNA, LMOD1` |
| 7 | Regulation Of Heart Contraction (GO:0008016) | 7/67 | 8.4 | 1.91e-05 | 1.25e-02 | `ATP2B4, CACNA1H, CALM2, DES, DMPK, PLN` |
| 8 | Homotypic Cell-Cell Adhesion (GO:0034109) | 6/46 | 10.5 | 2.12e-05 | 1.25e-02 | `ACTN1, CD99, CSRP1, FLNA, ILK, MYL9` |
| 9 | Myofibril Assembly (GO:0030239) | 6/46 | 10.5 | 2.12e-05 | 1.25e-02 | `CSRP1, FLNC, LMOD1, MYL9, PGM5, TPM1` |
| 10 | Regulation Of Muscle Contraction (GO:0006937) | 5/29 | 13.8 | 2.64e-05 | 1.40e-02 | `CNN1, DAPK3, MYL9, PPP1R12B, TPM1` |


### Kidney (`Kidney...Cortex`)

| Rank | GO Term | Overlap | Fold | $p$-value | $q$-value | Key Genes |
| :---: | :--- | :---: | :---: | :---: | :---: | :--- |
| 1 | Sodium Ion Homeostasis (GO:0055078) | 5/25 | 16.3 | 1.13e-05 | 2.35e-02 | `CYP4A11, FXYD2, SCNN1A, SLC12A1, SLC12A3` |
| 2 | Sodium Ion Transport (GO:0006814) | 8/89 | 7.3 | 1.30e-05 | 2.35e-02 | `SCNN1A, SLC12A1, SLC12A3, SLC17A3, SLC34A1, SLC5A12` |
| 3 | Pronephros Development (GO:0048793) | 3/5 | 49.0 | 1.77e-05 | 2.35e-02 | `HNF1B, PAX2, PAX8` |
| 4 | acyl-CoA Metabolic Process (GO:0006637) | 5/29 | 14.1 | 2.42e-05 | 2.35e-02 | `ACSF2, ACSM2A, ACSM2B, GLYAT, HMGCS2` |
| 5 | Nitrogen Compound Transport (GO:0071705) | 10/158 | 5.2 | 2.43e-05 | 2.35e-02 | `RHBG, RHCG, SLC13A3, SLC17A1, SLC17A3, SLC22A12` |
| 6 | Podocyte Development (GO:0072015) | 3/6 | 40.9 | 3.51e-05 | 2.35e-02 | `NPHS1, NPHS2, PODXL` |
| 7 | Proteolysis (GO:0006508) | 14/317 | 3.6 | 3.53e-05 | 2.35e-02 | `ANPEP, CNDP2, FCN3, GGT1, HPN, MME` |
| 8 | Inorganic Cation Transmembrane Transport (GO:0098662) | 13/279 | 3.8 | 3.90e-05 | 2.35e-02 | `ATP6V0A4, ATP6V1B1, FXYD2, HPN, KCNK5, RHBG` |
| 9 | Transepithelial Transport (GO:0070633) | 4/17 | 19.2 | 4.55e-05 | 2.35e-02 | `CLCNKA, CLCNKB, RHBG, RHCG` |
| 10 | Cellular Response To Copper Ion (GO:0071280) | 4/18 | 18.2 | 5.79e-05 | 2.35e-02 | `AQP2, MT1F, MT1G, MT1H` |


### Lung (`Lung`)

| Rank | GO Term | Overlap | Fold | $p$-value | $q$-value | Key Genes |
| :---: | :--- | :---: | :---: | :---: | :---: | :--- |
| 1 | Antigen Processing And Presentation Of Exogenous Peptide Antigen (GO:0002478) | 12/29 | 31.5 | 7.67e-16 | 4.07e-12 | `CTSD, FCER1G, HLA-A, HLA-DMA, HLA-DMB, HLA-DPA1` |
| 2 | Antigen Processing And Presentation Of Exogenous Peptide Antigen Via MHC Class II (GO:0019886) | 9/24 | 28.6 | 1.04e-11 | 1.84e-08 | `CTSD, FCER1G, HLA-DMA, HLA-DMB, HLA-DPA1, HLA-DRA` |
| 3 | Antigen Processing And Presentation Of Peptide Antigen Via MHC Class II (GO:0002495) | 9/24 | 28.6 | 1.04e-11 | 1.84e-08 | `CTSD, FCER1G, HLA-DMA, HLA-DMB, HLA-DPA1, HLA-DRA` |
| 4 | Positive Regulation Of Cytokine Production (GO:0001819) | 21/308 | 5.2 | 6.37e-10 | 8.46e-07 | `AGER, ATF4, CD14, CD74, CXCL17, CYBA` |
| 5 | Immunoglobulin Mediated Immune Response (GO:0016064) | 8/28 | 21.8 | 1.86e-09 | 1.98e-06 | `CD74, FCER1G, HLA-DMA, HLA-DMB, HLA-DPA1, HLA-DRA` |
| 6 | Defense Response To Bacterium (GO:0042742) | 16/183 | 6.7 | 2.25e-09 | 1.99e-06 | `ANXA3, AQP1, FCER1G, FGR, HLA-A, HLA-E` |
| 7 | MHC Class II Protein Complex Assembly (GO:0002399) | 6/12 | 38.1 | 4.06e-09 | 2.69e-06 | `HLA-DMA, HLA-DMB, HLA-DPA1, HLA-DRA, HLA-DRB1, HLA-DRB5` |
| 8 | Peptide Antigen Assembly With MHC Class II Protein Complex (GO:0002503) | 6/12 | 38.1 | 4.06e-09 | 2.69e-06 | `HLA-DMA, HLA-DMB, HLA-DPA1, HLA-DRA, HLA-DRB1, HLA-DRB5` |
| 9 | Antigen Processing And Presentation Of Endogenous Peptide Antigen (GO:0002483) | 7/21 | 25.4 | 5.92e-09 | 3.49e-06 | `HLA-A, HLA-B, HLA-C, HLA-DRA, HLA-DRB1, HLA-E` |
| 10 | Positive Regulation Of Leukocyte Mediated Cytotoxicity (GO:0001912) | 9/50 | 13.7 | 1.49e-08 | 7.88e-06 | `HLA-A, HLA-B, HLA-C, HLA-DRA, HLA-DRB1, HLA-E` |


### Nervous System (`Brain...Cortex`)

| Rank | GO Term | Overlap | Fold | $p$-value | $q$-value | Key Genes |
| :---: | :--- | :---: | :---: | :---: | :---: | :--- |
| 1 | Signal Release From Synapse (GO:0099643) | 9/37 | 19.6 | 5.12e-10 | 1.83e-06 | `CPLX1, CPLX2, RAB3A, SNAP25, STX1A, STXBP1` |
| 2 | Substantia Nigra Development (GO:0021762) | 9/39 | 18.6 | 8.54e-10 | 1.83e-06 | `BASP1, CALM1, CALM2, CALM3, GLUD1, INA` |
| 3 | Vesicle-Mediated Transport In Synapse (GO:0099003) | 7/18 | 31.4 | 1.12e-09 | 1.83e-06 | `BRSK1, CPLX1, CPLX2, RAB3A, SNAP25, STX1A` |
| 4 | Synaptic Vesicle Exocytosis (GO:0016079) | 9/41 | 17.7 | 1.38e-09 | 1.83e-06 | `CPLX1, CPLX2, RAB3A, RIMS3, SNAP25, STX1A` |
| 5 | Neurotransmitter Secretion (GO:0007269) | 9/42 | 17.3 | 1.74e-09 | 1.85e-06 | `CPLX1, CPLX2, RAB3A, SNAP25, STX1A, STXBP1` |
| 6 | Axon Development (GO:0061564) | 12/97 | 10.0 | 2.53e-09 | 2.23e-06 | `APBB1, APLP1, BRSK1, CCK, GAP43, GPM6B` |
| 7 | Regulation Of Neuronal Synaptic Plasticity (GO:0048168) | 8/34 | 19.0 | 6.48e-09 | 4.91e-06 | `CAMK2A, DLG4, GRIN1, NCDN, NSMF, RAB3A` |
| 8 | Regulated Exocytosis (GO:0045055) | 9/50 | 14.5 | 8.99e-09 | 5.96e-06 | `CPLX1, CPLX2, RAB3A, RIMS3, SNAP25, STX1A` |
| 9 | Neuron Projection Development (GO:0031175) | 15/188 | 6.4 | 1.16e-08 | 6.84e-06 | `ATCAY, DLG4, GPM6A, GPM6B, MAP2, MAPT` |
| 10 | Synaptic Vesicle Cycle (GO:0099504) | 8/37 | 17.5 | 1.33e-08 | 7.08e-06 | `BRSK1, CPLX1, CPLX2, RAB3A, SLC17A7, SNAP25` |


### Pancreas (`Pancreas`)

| Rank | GO Term | Overlap | Fold | $p$-value | $q$-value | Key Genes |
| :---: | :--- | :---: | :---: | :---: | :---: | :--- |
| 1 | Proteolysis (GO:0006508) | 20/317 | 5.2 | 1.69e-09 | 8.99e-06 | `ANPEP, BACE1, CEL, CELA2A, CELA2B, CELA3A` |
| 2 | Response To Endoplasmic Reticulum Stress (GO:0034976) | 10/107 | 7.7 | 6.90e-07 | 1.83e-03 | `BRSK2, CFTR, ERP27, HERPUD1, P4HB, PDIA2` |
| 3 | Positive Regulation Of Wound Healing (GO:0090303) | 6/40 | 12.3 | 8.07e-06 | 1.43e-02 | `CLDN1, CLDN3, CLDN4, REG3A, REG3G, XBP1` |
| 4 | Positive Regulation Of Response To Wounding (GO:1903036) | 5/27 | 15.2 | 1.63e-05 | 2.16e-02 | `CLDN1, CLDN3, CLDN4, REG3A, REG3G` |
| 5 | Regulation Of Wound Healing (GO:0061041) | 6/47 | 10.5 | 2.11e-05 | 2.23e-02 | `CLDN1, CLDN3, CLDN4, FOXA2, REG3A, REG3G` |
| 6 | Tight Junction Assembly (GO:0120192) | 6/49 | 10.1 | 2.69e-05 | 2.38e-02 | `CLDN1, CLDN10, CLDN3, CLDN4, CLDN7, LSR` |
| 7 | Response To Peptide Hormone (GO:0043434) | 6/54 | 9.1 | 4.72e-05 | 3.58e-02 | `CELA2A, REG1A, REG1B, REG3A, REG3G, XBP1` |
| 8 | Antimicrobial Humoral Immune Response Mediated By Antimicrobial Peptide (GO:0061844) | 6/56 | 8.8 | 5.82e-05 | 3.86e-02 | `DEFB1, PLA2G1B, REG1A, REG1B, REG3A, REG3G` |
| 9 | Antimicrobial Humoral Response (GO:0019730) | 7/85 | 6.8 | 7.74e-05 | 4.56e-02 | `DEFB1, PLA2G1B, PRSS3, REG1A, REG1B, REG3A` |
| 10 | Insulin Metabolic Process (GO:1901142) | 3/9 | 27.4 | 1.41e-04 | 7.47e-02 | `CELA2A, ERO1B, P4HB` |


### Skin (`Skin...Sun.Exposed..Lower.leg.`)

| Rank | GO Term | Overlap | Fold | $p$-value | $q$-value | Key Genes |
| :---: | :--- | :---: | :---: | :---: | :---: | :--- |
| 1 | Epidermis Development (GO:0008544) | 28/82 | 28.9 | 3.54e-34 | 1.88e-30 | `CALML5, CASP14, CDSN, COL17A1, COL7A1, CRABP2` |
| 2 | Skin Development (GO:0043588) | 17/67 | 21.5 | 1.43e-18 | 3.80e-15 | `ACER1, ASPRV1, CDSN, CSTA, DHCR24, DSP` |
| 3 | Intermediate Filament Organization (GO:0045109) | 16/65 | 20.9 | 2.61e-17 | 4.62e-14 | `DSP, KRT1, KRT10, KRT14, KRT15, KRT16` |
| 4 | Epidermal Cell Differentiation (GO:0009913) | 14/52 | 22.8 | 6.88e-16 | 7.40e-13 | `CDSN, CSTA, DSP, EVPL, IVL, KRT10` |
| 5 | Keratinocyte Differentiation (GO:0030216) | 13/41 | 26.9 | 6.98e-16 | 7.40e-13 | `CDSN, CSTA, DSP, EVPL, IVL, KRT10` |
| 6 | Peptide Cross-Linking (GO:0018149) | 11/26 | 35.9 | 2.90e-15 | 2.57e-12 | `CSTA, DSP, EVPL, IVL, KRT1, KRT10` |
| 7 | Establishment Of Skin Barrier (GO:0061436) | 8/18 | 37.7 | 1.25e-11 | 9.47e-09 | `ALOX12B, CLDN1, FLG2, IL18, KRT16, SFN` |
| 8 | Skin Epidermis Development (GO:0098773) | 8/20 | 33.9 | 3.53e-11 | 2.34e-08 | `ALOX12B, CLDN1, FLG2, IL18, KRT16, SFN` |
| 9 | Positive Regulation Of Epidermis Development (GO:0045684) | 5/7 | 60.5 | 4.43e-09 | 2.61e-06 | `KRT10, KRT2, SFN, SULT2B1, TMEM79` |
| 10 | Supramolecular Fiber Organization (GO:0097435) | 18/308 | 5.0 | 2.36e-08 | 1.25e-05 | `CDSN, DSP, KRT1, KRT10, KRT14, KRT15` |


### Soft Tissue (`Cells...Cultured.fibroblasts`)

| Rank | GO Term | Overlap | Fold | $p$-value | $q$-value | Key Genes |
| :---: | :--- | :---: | :---: | :---: | :---: | :--- |
| 1 | Extracellular Matrix Organization (GO:0030198) | 17/168 | 7.7 | 7.59e-11 | 4.02e-07 | `CCDC80, COL12A1, COL1A1, COL1A2, COL3A1, COL5A1` |
| 2 | Collagen Fibril Organization (GO:0030199) | 9/41 | 16.6 | 2.41e-09 | 6.40e-06 | `COL12A1, COL1A1, COL1A2, COL3A1, COL5A1, COL5A2` |
| 3 | Negative Regulation Of Apoptotic Process (GO:0043066) | 22/460 | 3.6 | 1.73e-07 | 3.06e-04 | `ANXA5, ARF4, AXL, CAV1, CFL1, CITED2` |
| 4 | Positive Regulation Of Cell Migration (GO:0030335) | 16/262 | 4.6 | 3.80e-07 | 5.04e-04 | `ADAM9, CAV1, COL1A1, ENPP2, FN1, HIF1A` |
| 5 | Regulation Of Cell Migration (GO:0030334) | 20/417 | 3.6 | 6.27e-07 | 5.96e-04 | `ACTG1, ADAM9, CAV1, CITED2, COL1A1, CORO1C` |
| 6 | Supramolecular Fiber Organization (GO:0097435) | 17/308 | 4.2 | 6.73e-07 | 5.96e-04 | `ACTN1, CNN2, COL12A1, COL1A1, COL1A2, COL3A1` |
| 7 | Integrin-Mediated Signaling Pathway (GO:0007229) | 9/82 | 8.3 | 1.27e-06 | 9.52e-04 | `ADAM9, COL3A1, FBLN1, FN1, ITGA5, ITGB1` |
| 8 | Glycolytic Process (GO:0006096) | 6/28 | 16.2 | 1.44e-06 | 9.52e-04 | `ENO1, GAPDH, LDHA, PGK1, PKM, TPI1` |
| 9 | Negative Regulation Of Programmed Cell Death (GO:0043069) | 18/371 | 3.7 | 2.01e-06 | 1.18e-03 | `ANXA5, ARF4, AXL, CFL1, CITED2, DKK1` |
| 10 | Endodermal Cell Differentiation (GO:0035987) | 6/31 | 14.7 | 2.72e-06 | 1.25e-03 | `COL12A1, FN1, ITGA5, LAMB1, MMP14, MMP2` |


### Thyroid (`Thyroid`)

| Rank | GO Term | Overlap | Fold | $p$-value | $q$-value | Key Genes |
| :---: | :--- | :---: | :---: | :---: | :---: | :--- |
| 1 | Thyroid Hormone Generation (GO:0006590) | 7/10 | 56.9 | 4.40e-12 | 2.34e-08 | `CPQ, DIO1, DIO2, DUOX1, DUOX2, FOXE1` |
| 2 | Gland Development (GO:0048732) | 8/74 | 8.8 | 3.38e-06 | 8.96e-03 | `CDK5RAP3, EZR, FOXE1, HES1, NKX2-1, PAX8` |
| 3 | Regulation Of Cold-Induced Thermogenesis (GO:0120161) | 10/143 | 5.7 | 1.07e-05 | 1.89e-02 | `ALDH1A1, ARRDC3, DIO2, EPAS1, FABP4, GJA1` |
| 4 | Cellular Response To Zinc Ion (GO:0071294) | 4/14 | 23.2 | 2.02e-05 | 2.67e-02 | `MT1E, MT1F, MT1G, MT1X` |
| 5 | Cellular Response To Copper Ion (GO:0071280) | 4/18 | 18.0 | 5.93e-05 | 5.47e-02 | `MT1E, MT1F, MT1G, MT1X` |
| 6 | Thyroid Gland Development (GO:0030878) | 3/7 | 34.8 | 6.19e-05 | 5.47e-02 | `NKX2-1, PAX8, TG` |
| 7 | Negative Regulation Of Cell-Cell Adhesion Mediated By Cadherin (GO:2000048) | 3/8 | 30.5 | 9.81e-05 | 5.98e-02 | `EPCAM, RGCC, VEGFA` |
| 8 | Negative Regulation Of Cell-Cell Adhesion (GO:0022408) | 5/39 | 10.4 | 1.09e-04 | 5.98e-02 | `CDH1, EPCAM, RGCC, SPINT2, VEGFA` |
| 9 | Response To Cadmium Ion (GO:0046686) | 4/21 | 15.5 | 1.13e-04 | 5.98e-02 | `MT1E, MT1F, MT1G, MT1X` |
| 10 | Response To Copper Ion (GO:0046688) | 4/21 | 15.5 | 1.13e-04 | 5.98e-02 | `MT1E, MT1F, MT1G, MT1X` |


### Urogenital System (`Prostate`)

| Rank | GO Term | Overlap | Fold | $p$-value | $q$-value | Key Genes |
| :---: | :--- | :---: | :---: | :---: | :---: | :--- |
| 1 | Intermediate Filament Organization (GO:0045109) | 8/65 | 10.2 | 1.08e-06 | 5.76e-03 | `DES, KRT14, KRT15, KRT17, KRT19, KRT5` |
| 2 | Supramolecular Fiber Organization (GO:0097435) | 15/308 | 4.0 | 4.94e-06 | 1.14e-02 | `CNN1, DES, EFEMP2, ELMO3, KRT14, KRT15` |
| 3 | Epidermis Development (GO:0008544) | 8/82 | 8.1 | 6.44e-06 | 1.14e-02 | `COL7A1, DLL1, GRHL2, HOXB13, KRT14, KRT15` |
| 4 | Golgi To Plasma Membrane Transport (GO:0006893) | 6/45 | 11.0 | 1.57e-05 | 1.68e-02 | `EXOC7, GGA2, KRT18, RAB34, STEAP2, VAMP5` |
| 5 | Positive Regulation Of Response To Wounding (GO:1903036) | 5/27 | 15.3 | 1.58e-05 | 1.68e-02 | `CLDN3, CLDN4, MDK, MYLK, PTN` |
| 6 | Intermediate Filament Bundle Assembly (GO:0045110) | 3/6 | 41.3 | 3.38e-05 | 2.99e-02 | `KRT14, NEFH, PKP1` |
| 7 | Epithelial Cell Development (GO:0002064) | 4/18 | 18.4 | 5.53e-05 | 3.94e-02 | `CLDN3, GRHL2, RAB25, TMEM79` |
| 8 | Actin Filament Organization (GO:0007015) | 9/143 | 5.2 | 5.94e-05 | 3.94e-02 | `BAIAP2L1, CNN1, EFS, ELMO3, LCP1, LMOD1` |
| 9 | Skin Epidermis Development (GO:0098773) | 4/20 | 16.5 | 8.59e-05 | 5.06e-02 | `CLDN4, DLL1, SFN, TMEM79` |
| 10 | Muscle Contraction (GO:0006936) | 7/91 | 6.4 | 1.15e-04 | 6.10e-02 | `CACNA1H, DES, LMOD1, MYH11, MYLK, SMTN` |


