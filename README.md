# Tissue-Specific Gene Weighting Enables Interpretable Drug Response Prediction

A tissue-aware deep learning framework for predicting anticancer drug response from genomic profiles and molecular drug representations. By integrating tissue-specific gene weighting with cross-attention-based multimodal learning, the model achieves strong predictive accuracy ($R^2 = 0.947$, Pearson $r = 0.977$) while providing inherently interpretable gene-importance rankings.

> **Paper**: *Tissue-Specific Gene Weighting Enables Interpretable Drug Response Prediction*  
> Submitted to *Bioinformatics* (Oxford University Press)

## Overview

Existing deep learning models for drug response prediction typically ignore tissue-specific gene expression patterns and rely on post-hoc explanation methods. Our framework addresses both limitations:

1. **Tissue-specific gene weighting** — ROKU-derived weights from GTEx expression data suppress housekeeping genes and emphasize tissue-preferential signals (accounts for 89% of total performance gain).
2. **Cross-attention integration** — Drug embeddings (query) attend to gene tokens (key/value), producing drug-specific gene-importance rankings as part of the prediction.
3. **Biological validation** — Saliency analysis recovers known biomarkers (e.g., BRAF at rank #2 for Dabrafenib), reveals mechanism-based drug clustering ($p = 3.1 \times 10^{-4}$), and correlates with literature co-occurrence ($r = 0.41$, $p = 0.009$).

## Architecture

| Component | Details |
|---|---|
| **Drug Encoder** | SMILES Transformer (2 × 2-layer blocks, 4 heads, dim=256) |
| **Genomic Encoder** | MLP (35,830 → 512 → 16 × 256 gene tokens) |
| **Fusion** | Multi-head cross-attention (4 heads, dim=256) |
| **Gene Weighting** | ROKU algorithm applied to GTEx (54 tissues → 13 cancer types) |
| **Output** | ln(IC₅₀) regression |

## Installation

### Requirements
- Python 3.8+
- PyTorch ≥ 1.12
- CUDA-compatible GPU

### Setup
```bash
git clone https://github.com/june0604/drug-response-prediction.git
cd drug-response-prediction
pip install -r requirements.txt
```

## Data

### Download

Processed datasets are available on Zenodo (DOI to be assigned upon acceptance).

Place the data files in the `data/` directory:

| File | Description | Source |
|---|---|---|
| `pancacer.csv` | Drug response (IC₅₀) | [GDSC](https://www.cancerrxgene.org/) |
| `roku_hdm_scaled.csv` | ROKU-weighted expression profiles | [CCLE](https://depmap.org/portal/) + [GTEx](https://gtexportal.org/) |
| `ccle_mut_beforeROKU.csv` | Binary somatic mutation profiles | [CCLE](https://depmap.org/portal/) |

### Data Preparation

```bash
# Generate the combined model input from raw data files
python workspace/prepare_data.py
```

This produces `data/input_data.pkl` used for training.

## Quick Start

### Training

```bash
bash train.sh
```

The training script uses `torchrun` for distributed training. Key hyperparameters (modifiable in `train.sh`):

| Parameter | Default | Description |
|---|---|---|
| `--model` | `bert` | Model architecture |
| `--batch_size` | `64` | Training batch size |
| `--epochs` | `256` | Maximum training epochs |
| `--loss` | `huber` | Loss function (Huber / smooth L1) |
| `--optimizer` | `AdamW` | Optimizer |
| `--learning_rate` | `1e-3` | Learning rate |
| `--early_stop_threshold` | `10` | Early stopping patience |

### Inference / Evaluation

```bash
bash train.sh  # with --load "yes" --test_model "best_model"
```

Set `--load "yes"` and `--test_model` to the checkpoint name in `weights/` to run evaluation only.

### Baseline Reproduction

To reproduce all baseline results reported in the paper:

```bash
bash baselines/train_baselines.sh
```

This trains Ridge Regression, Simple MLP, WGRMF, and GraphDRP on the same data split.

## Project Structure

```
drug-response-prediction/
├── train.sh                  # Main training script
├── workspace/
│   ├── main.py               # Training entry point
│   ├── Trainer.py            # Training loop and evaluation
│   ├── dataset.py            # Data loading and preprocessing
│   ├── arg.py                # Argument parsing
│   ├── prepare_data.py       # Data preparation pipeline
│   └── analyze_samples.py    # Saliency analysis
├── networks/
│   ├── Chem_BERT.py          # SMILES Transformer encoder
│   ├── CrossAttention.py     # Multi-head cross-attention
│   └── MLP.py                # Genomic MLP encoder
├── utils/
│   ├── utils.py              # Training utilities
│   └── transforms.py         # Data transforms
├── baselines/                # Baseline implementations
│   ├── train_baselines.sh    # Run all baselines
│   ├── train_ridge.py        # Ridge Regression
│   ├── train_mlp.py          # Simple MLP
│   ├── train_wgrmf.py        # WGRMF
│   └── train_graphdrp.py     # GraphDRP
├── visualization/            # Figure generation scripts
├── data/                     # Dataset files (not tracked)
└── weights/                  # Model checkpoints (not tracked)
```

## Results

| Method | R² | Pearson r | MSE | Interpretability |
|---|---|---|---|---|
| Ridge Regression | 0.111 | 0.346 | 6.296 | No |
| Simple MLP | 0.301 | 0.556 | 4.955 | No |
| WGRMF | 0.778 | 0.889 | 1.572 | No |
| GraphDRP | 0.815 | 0.904 | 1.311 | Post-hoc |
| **Ours** | **0.947** | **0.977** | **0.406** | **Inherent** |

All baselines were reimplemented and trained on the identical GDSC1 dataset (181 drugs, 682 cell lines, 114,215 pairs) using the same train/validation/test split.

## Citation

If you use this code in your research, please cite:

```bibtex
@article{lee2026tissue,
  title={Tissue-Specific Gene Weighting Enables Interpretable Drug Response Prediction},
  author={Lee, Junhyeok and Seo, Jiwon and Ko, Younhee},
  journal={Bioinformatics},
  year={2026},
  note={Submitted}
}
```

## License

This project is licensed under the MIT License.

## Contact

- Younhee Ko (Corresponding Author): younko@hufs.ac.kr
- Junhyeok Lee: june0604@uw.edu
