import pandas as pd
import numpy as np
from tqdm import trange
import torch
from torch.utils.data import Dataset



class CustomDataset(Dataset):
    def __init__(self, states, load=None):
        super(CustomDataset,self)
        print("-"*10,"Start Dataset Initialization","-"*10)
        if isinstance(load, pd.DataFrame):
            #  self.df = pd.read_csv('./input_data.csv')
             self.df = load
        else:
            '''Load Dataframe'''
            ref = pd.read_csv("/home/pjja2556/june/drug-response-prediction/pancacer.csv")
            # drug = pd.read_csv('/home/pjja2556/june/drug-response-prediction/drug_fp.csv')
            drug = pd.read_csv('/home/pjja2556/june/drug-response-prediction/smiles/classification_input.csv')
            gex = pd.read_csv('/home/pjja2556/june/drug-response-prediction/roku_hdm_scaled.csv')
            mut = pd.read_csv('/home/pjja2556/june/drug-response-prediction/ccle_mut_beforeROKU.csv')

            exp_dic = self.df_to_dic(gex,"GEX")
            mut_dic = self.df_to_dic(mut,"MUT")
            drug_dic = self.df_to_dic(drug,"DRUG",check_drug=True)

            input_list = []
            for i in trange(len(ref), 
                            desc=f"Total",
                            leave=True):
                d = ref["Drug Name"][i]
                cell = ref["Cell Line Name"][i]
                tissue = ref["Tissue"][i]
                sub_tissue = ref["Tissue Sub-type"][i]
                ic50 = ref["IC50"][i]
                
                if d in drug_dic.keys():
                    if cell in mut_dic.keys() and cell in exp_dic.keys():
                        temp = [d,cell,tissue,sub_tissue,drug_dic[d],exp_dic[cell].values,mut_dic[cell].values,ic50]
                        input_list.append(temp)
            
            df = pd.DataFrame(input_list, columns=["Drug","Cell","Tissue","SubTissue","Smiles","EXP","MUT","IC50"])
            self.df = self.split_train_valid_test(df)
            self.df.to_csv('./input_data.csv',index=False)
        
        '''split df'''
        self.df = self.df[self.df['split']==states]
        if states == "train":
             self.df = df.sample(frac=1.0)
        self.df.reset_index(drop=True, inplace=True)
        
        '''token'''
        self.vocab = Vocab()
        self.max_ = 188
        self.ic50_max = self.df['IC50'].max()
        self.ic50_min = self.df['IC50'].min()
        print(f"Total {states} : {self.df.shape}")

    def df_to_dic(self,df,desc,check_drug=False):
        return_dic = {}
        for i in trange(len(df), 
                        desc=f"{desc}",
                        leave=False):
            if check_drug==False:
                key = df["1"][i] ##cell
                value = df.iloc[i,3:]
            else:
                key = df.iloc[i,1] ##cmpdname
                value = df.iloc[i,3] ##canonical smiles
            if key not in return_dic.keys():
                return_dic[key]=value
        return return_dic

    def split_train_valid_test(self, df):
         train_indices = df.sample(frac=0.8, random_state=42).index
         other_indices = df.index.difference(train_indices)
         valid_indices = other_indices[:len(other_indices)//2]
         test_indices = other_indices[len(other_indices)//2:]
         df['split'] = 'test'
         df.loc[train_indices, 'split'] = 'train'
         df.loc[valid_indices, 'split'] = 'valid'
         return df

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
        y = (y - self.ic50_min) / (self.ic50_max - self.ic50_min+1e-60) ## min-max scaling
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
     ds = CustomDataset(states='train')
     x,sm,y = ds[0]
     print(x.shape, sm.shape)

