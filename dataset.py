import pandas as pd
import numpy as np
from tqdm import trange
import torch
from torch.utils.data import Dataset



class CustomDataset(Dataset):
    def __init__(self,ref, drug, gex, mut, states):
        super(CustomDataset,self)
        print("-"*10,"Start Dataset Initialization","-"*10)
        exp_dic = self.df_to_dic(gex,"GEX")
        mut_dic = self.df_to_dic(mut,"MUT")
        drug_dic = self.df_to_dic(drug,"DRUG",True)

        input_list = []
        for i in trange(len(ref), 
                        desc=f"Total",
                        leave=True):
            drug = ref["Drug Name"][i]
            cell = ref["Cell Line Name"][i]
            tissue = ref["Tissue"][i]
            sub_tissue = ref["Tissue Sub-type"][i]
            ic50 = ref["IC50"][i]
            
            if drug in drug_dic.keys():
                if cell in mut_dic.keys() and cell in exp_dic.keys():
                    temp = [drug,cell,tissue,sub_tissue,drug_dic[drug].values,exp_dic[cell].values,mut_dic[cell].values,ic50]
                    input_list.append(temp)
        self.df = pd.DataFrame(input_list, columns=["Drug","Cell","Tissue","SubTissue","SSP","EXP","MUT","IC50"])
        
        self.ic50_max = self.df['IC50'].max()
        self.ic50_min = self.df['IC50'].min()
        if states == "valid":
            self.df = self.df[::500]
            self.df.reset_index(drop=True, inplace=True)
        print(f"Recognized dataframe : {len(self.df)}")

    def df_to_dic(self,df,desc,drug=False):
        return_dic = {}
        for i in trange(len(df), 
                        desc=f"{desc}",
                        leave=False):
            if drug==False:
                key = df["1"][i]
                value = df.iloc[i,3:]
            else:
                key = df.columns[i]
                value = df.iloc[:,i]
            if key not in return_dic.keys():
                return_dic[key]=value
        return return_dic

    def __len__(self):
        return len(self.df)

    def __getitem__(self, index):

        # drug_name = self.df["Drug"][index]
        # cell_line = self.df["Cell"][index]
        # tissue = self.df["Tissue"][index]
        # sub = self.df["SubTissue"][index]
        
        ssp_x = torch.tensor(self.df["SSP"][index].astype(np.float32), dtype=torch.float32)
        exp_x = torch.tensor(self.df["EXP"][index].astype(np.float32), dtype=torch.float32)
        mut_x = torch.tensor(self.df["MUT"][index].astype(np.float32), dtype=torch.float32)
        x = torch.cat((ssp_x,exp_x,mut_x),dim=0)
        y = torch.tensor(self.df["IC50"][index].astype(np.float32),dtype=torch.float32)
        y = (y - self.ic50_min) / (self.ic50_max - self.ic50_min+1e-60)

        return x,y


#Debugging
# ref = pd.read_csv('./pancacer.csv')
# drug = pd.read_csv('./drug_fp.csv')
# gex = pd.read_csv('./roku_hdm_scaled.csv')
# mut = pd.read_csv('./ccle_mut_beforeROKU.csv')
# ds = CustomDataset(0,ref,drug,gex,mut)
# x,y = ds[0]
# print(x.shape, y.shape)
# print(x.dtype, y.dtype)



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

		self.dict = {s: i for i, s in enumerate(self.voca_list)}

	def __len__(self):
		return len(self.voca_list)


class SmilesDataset(Dataset):
    def __init__(self, df, vocab, max_):
        self.vocab = vocab
        self.df = df
        self.max_ = max_
        # self.atom_vocab = ['C', 'O', 'n', 'c', 'F', 'N', 'S', 's', 'o', 'P', 'R', 'L', 'X', 'B', 'I', 'i', 'p', 'A']
        self.label_list = ['Mitosis','Other','DNA replication','RTK signaling','Hormone-related','Other, kinases',
                           'EGFR signaling','Chromatin histone acetylation','Protein stability and degradation','ABL signaling',
                           'PI3K/MTOR signaling','Genome integrity','ERK MAPK signaling','Cell cycle','Apoptosis regulation',
                           'JNK and p38 signaling','IGF1R signaling','Chromatin other','Metabolism','p53 pathway','WNT signaling','Cytoskeleton','Chromatin histone methylation']
        self.label_dict = {s: i for i, s in enumerate(self.label_list)}

    def __len__(self):
        return len(self.df)
    
    def smiles_tokenizer(self,smiles):
        tokens = [i for i in smiles]
        output_label = []
        for i, token in enumerate(tokens):
            
            output_label.append(self.vocab.dict.get(token, self.vocab.unk_index))
        return tokens, output_label
    
    def pathway_to_label(self,label):
        label = str(label)
        if label not in self.label_list:
            cats = self.label_dict['Other, kinases']
        else:
            cats = self.label_dict[label]
        return cats

    def one_hot_label(self,label):
        one_hot = np.zeros(len(self.label_list))
        one_hot[label] = 1
        return one_hot

    def __getitem__(self, idx):
        item = self.df['canonicalsmiles'][idx]
        target = self.df['pathway'][idx]
        input_smiles, input_token = self.smiles_tokenizer(item)
        input_data = [self.vocab.start_index] + input_token + [self.vocab.end_index]

        padding = [0 for _ in range(self.max_ - len(input_data))]
        input_data.extend(padding)
        input_data = torch.tensor(input_data).type(torch.int32)

        label = self.pathway_to_label(target)
        label = self.one_hot_label(label)
        label = torch.tensor(label).type(torch.float32)

        return input_data, label