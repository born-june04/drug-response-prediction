import os
import pandas as pd
import numpy as np
import torch
from torch.utils.data import Dataset

_BASE_DIR = os.path.dirname(os.path.abspath(__file__))                  # src/data/
_ROOT_DIR = os.path.dirname(os.path.dirname(_BASE_DIR))                  # project root
_INPUT_PKL = os.path.join(_ROOT_DIR, "data", "input_data.pkl")


class CustomDataset(Dataset):
    def __init__(self, states, load=None):
        super(CustomDataset, self)
        print("-" * 10, "Start Dataset Initialization", "-" * 10)

        if isinstance(load, pd.DataFrame):
            self.df = load
        else:
            if not os.path.exists(_INPUT_PKL):
                raise FileNotFoundError(
                    f"{_INPUT_PKL} not found.\n"
                    "Run `python prepare_data.py` first to build the dataset."
                )
            self.df = pd.read_pickle(_INPUT_PKL)

        self.full_df = self.df.copy()
        self.df = self.df[self.df["split"] == states]
        if states == "train":
            self.df = self.df.sample(frac=1.0)
        self.df.reset_index(drop=True, inplace=True)

        self.vocab = Vocab()
        self.max_ = 188
        # Use train-only stats to prevent data leakage
        train_ic50 = self.full_df[self.full_df["split"] == "train"]["IC50"]
        self.ic50_mean = train_ic50.mean()
        self.ic50_std  = train_ic50.std()
        print(f"Total {states} : {self.df.shape}")
        print(f"IC50 z-score stats: mean={self.ic50_mean:.4f}, std={self.ic50_std:.4f}")

    def __len__(self):
        return len(self.df)
    
    def smiles_tokenizer(self,smiles):
        tokens = [i for i in smiles]
        output_label = []
        for i, token in enumerate(tokens):
            output_label.append(self.vocab.dict.get(token, self.vocab.unk_index))

        return tokens, output_label

    def __getitem__(self, index):

        item = self.df["Smiles"][index]
        input_smiles, input_token = self.smiles_tokenizer(item)
        input_data = [self.vocab.start_index] + input_token + [self.vocab.end_index]

        # Truncate if longer than max length
        if len(input_data) > self.max_:
            input_data = input_data[:self.max_]

        padding = [0 for _ in range(self.max_ - len(input_data))]
        input_data.extend(padding)
        smiles_input = torch.tensor(input_data).type(torch.int32)
        
        # ssp_x = torch.tensor(self.df["SSP"][index].astype(np.float32), dtype=torch.float32)
        exp_x = torch.tensor(self.df["EXP"][index].astype(np.float32), dtype=torch.float32)
        mut_x = torch.tensor(self.df["MUT"][index].astype(np.float32), dtype=torch.float32)
        x = torch.cat((exp_x,mut_x),dim=0)

        y = torch.tensor(self.df["IC50"][index].astype(np.float32),dtype=torch.float32)
        y = (y - self.ic50_mean) / (self.ic50_std + 1e-60) ## z-score standardization
        return x,smiles_input,y



class Vocab(object):
	def __init__(self):
		self.pad_index = 0
		self.mask_index = 1
		self.unk_index = 2
		self.start_index = 3
		self.end_index = 4

		# check 'Na' later
		self.voca_list = ['<pad>', '<mask>', '<unk>', '<start>', '<end>'] + ['C', '[', '@', 'H', ']', '1', 'O', \
							'(', 'n', '2', 'c', 'F', ')', '=', 'N', '3', 'S', '/', 's', '-', '+', 'o', 'P', \
							 'R', '\\', 'L', '#', 'X', '6', 'B', '7', '4', 'I', '5', 'i', 'p', '8', '9', '%', '0', '.', ':', 'A']

		self.dict = {s: i+5 for i, s in enumerate(self.voca_list)}

	def __len__(self):
		return len(self.voca_list)+5 ## add necessaries



if __name__ == "__main__":
    vocab = Vocab()
    print(vocab.__len__())
    ds = CustomDataset(states="train")
    x, sm, y = ds[0]
    print(x.shape, sm.shape)

