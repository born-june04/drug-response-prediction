# Drug Response Prediction with Tissue-Specific Genomic Profiles

A deep learning framework for predicting drug response using tissue-specific genomic profiles and molecular drug representations. This project combines ChemBERT for molecular encoding and tissue-specific genomic features for accurate drug response prediction.

## 🚀 Quick Start

To train the model, simply run:

```bash
sh train_ddp.sh
```

## 📋 Overview

This project addresses the critical challenge of predicting drug response in cancer treatment by leveraging:

- **Molecular Profile**: Drug structures encoded through BERT architecture to capture deep molecular features
- **Genomic Profile**: Tissue-specific genomic data processed through MLP layers (pre-weighted for tissue specificity)
- **Cross-Attention Fusion**: Advanced attention mechanism to combine molecular and genomic features

## 🏗️ Architecture

### Molecular Encoding (ChemBERT)
- **SMILES BERT**: Transformer-based encoder for molecular structure representation
- **Vocabulary Size**: 53 tokens
- **Max Length**: 188 characters
- **Feature Dimension**: 256
- **Depth**: 14 transformer layers

### Genomic Processing (MLP)
- **Input Dimension**: 35,830 genomic features
- **Architecture**: Multi-layer perceptron with residual connections
- **Layers**: 35,830 → 10,000 → 5,000 → 1,024 → 256
- **Tissue Specificity**: Pre-weighted through tissue-specific processing

### Feature Fusion
- **Cross-Attention Module**: Multi-head cross-attention between molecular and genomic features
- **Output Dimension**: 256 features
- **Classification**: Sigmoid activation for drug response prediction

## 📊 Dataset

The model uses multiple data sources:

1. **pancancer.csv**: Drug response data from GDSC
   - Columns: Drug name, Cell line name, Tissue name, Sub-type tissue name, IC50 value

2. **roku_hdm_scaled.csv**: Tissue-specific genomic profiles
   - Source: CCLE → ROKU scaled
   - Columns: Tissue name, Cell line name, genes

3. **ccle_mut_beforeROKU.csv**: Mutation data
   - Source: Cancer Cell Line Encyclopedia (CCLE)
   - Columns: Tissue name, Cell line name, genes

4. **drug_fp.csv**: Drug fingerprints
   - Source: GDSC drug → PubChem → Tanimoto similarity distance

5. **model_input_data.csv**: Combined dataset for training
   - Columns: Drug, Cell, Tissue, SubTissue, SSP, EXP, MUT, IC50

## 🛠️ Installation

### Prerequisites
- Python 3.7+
- PyTorch
- CUDA (for GPU training)

### Setup
```bash
# Clone the repository
git clone <repository-url>
cd drug-response-prediction

# Install dependencies
pip install torch torchvision torchaudio
pip install wandb  # for experiment tracking
```

## 🚀 Usage

### Training

The main training script uses distributed data parallel (DDP) for efficient training:

```bash
sh train_ddp.sh
```

### Training Configuration

The training script supports various hyperparameters:

- **Model**: BERT architecture
- **Batch Size**: 16 (configurable)
- **Epochs**: 2048
- **Loss Function**: MSE
- **Optimizer**: Adam
- **Learning Rate**: 1e-03 (with cosine warmup scheduling)
- **Weight Decay**: 1e-04

### Key Parameters

```bash
torchrun --nnodes=1 --nproc_per_node=1 --node_rank=0 \
         --master_addr="220.67.121.134" --master_port=2023 \
         train_ddp.py \
         --model "bert" \
         --batch_size 16 \
         --epochs 2048 \
         --loss "mse" \
         --optimizer "Adam" \
         --learning_rate 1e-03 \
         --scheduler "cosinewarmlr_v2" \
         --wandb "no"
```

## 📁 Project Structure

```
drug-response-prediction/
├── train_ddp.sh          # Main training script
├── train_ddp.py          # Training entry point
├── Trainer_ddp.py        # Distributed training logic
├── dataset.py            # Data loading and preprocessing
├── networks/
│   ├── Chem_BERT.py      # BERT model for molecular encoding
│   ├── CrossAttention.py # Cross-attention mechanism
│   └── MLP.py           # MLP layers for genomic processing
├── utils/                # Utility functions
├── weights/              # Model checkpoints
└── data/                 # Dataset files
```

## 🔬 Model Details

### DP_BERT Architecture
```python
class DP_BERT(nn.Module):
    def __init__(self, vocab_size=53, max_len=188, n_classes=1):
        self.bert = Smiles_BERT(...)        # Molecular encoding
        self.gx = Genomics_layer()          # Genomic processing
        self.mca = MCA(...)                 # Cross-attention fusion
        self.classification = classification_layer(...)  # Output layer
```

### Key Features
- **Tissue-Specific Processing**: Genomic features are pre-processed with tissue specificity
- **Deep Molecular Understanding**: BERT captures complex molecular patterns
- **Attention-Based Fusion**: Cross-attention mechanism for optimal feature combination
- **Residual Connections**: Improved gradient flow in genomic processing layers

## 📈 Performance

The model is designed to achieve high accuracy in drug response prediction by:
- Leveraging tissue-specific genomic context
- Capturing deep molecular representations
- Using advanced attention mechanisms for feature fusion


## 📄 License

This project is licensed under the MIT License - see the LICENSE file for details.

## 📚 References

- ROKU
- Genomics of Drug Sensitivity in Cancer (GDSC)
- Cancer Cell Line Encyclopedia (CCLE)
- BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding
- Cross-Attention Mechanisms for Multi-Modal Learning

## 🆘 Support

For questions and support, please open an issue in the repository or contact the maintainers.
