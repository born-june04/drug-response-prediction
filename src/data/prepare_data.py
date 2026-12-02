#!/usr/bin/env python3
"""
Build input_data.pkl from raw source files.

Run once before training:
    python prepare_data.py

Output:
    input_data.pkl  — merged drug-response table with train/valid/test split
                      (pickle preserves numpy arrays without truncation)
"""
import os
import pandas as pd
import numpy as np
from tqdm import trange

_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
_ROOT_DIR = os.path.dirname(os.path.dirname(_SCRIPT_DIR))
_DATA_DIR = os.path.join(_ROOT_DIR, "data")
os.makedirs(_DATA_DIR, exist_ok=True)
OUTPUT_PATH = os.path.join(_DATA_DIR, "input_data.pkl")


def _resolve_data_file(filename):
    in_data = os.path.join(_DATA_DIR, filename)
    return in_data if os.path.exists(in_data) else os.path.join(_ROOT_DIR, filename)


def df_to_dic(df, desc, check_drug=False):
    result = {}
    for i in trange(len(df), desc=desc, leave=False):
        if not check_drug:
            key   = df["1"][i]
            value = df.iloc[i, 3:]
        else:
            key   = df.iloc[i, 1]
            value = df.iloc[i, 3]
        if key not in result:
            result[key] = value
    return result


def load_drug_aliases():
    """Load pancacer→SMILES name mapping from PubChem-matched CSV."""
    alias_path = _resolve_data_file("new_drug_matches.csv")
    alias = {}
    if os.path.exists(alias_path):
        df = pd.read_csv(alias_path)
        for _, row in df.iterrows():
            # pancacer name → SMILES file name
            alias[row["pancacer_name"]] = row["smiles_name"]
        print(f"  Loaded {len(alias)} drug name aliases from {alias_path}")
    else:
        print(f"  Warning: {alias_path} not found — no drug aliases loaded")
    return alias


def build_input_table():
    print("Loading raw data...")
    ref  = pd.read_csv(_resolve_data_file("pancacer.csv"))
    drug = pd.read_csv(os.path.join(_ROOT_DIR, "src", "smiles", "classification_input.csv"))
    gex  = pd.read_csv(_resolve_data_file("roku_hdm_scaled.csv"))
    mut  = pd.read_csv(_resolve_data_file("ccle_mut_beforeROKU.csv"))

    exp_dic  = df_to_dic(gex,  "GEX")
    mut_dic  = df_to_dic(mut,  "MUT")
    drug_dic = df_to_dic(drug, "DRUG", check_drug=True)

    # Load drug name aliases (pancacer name → SMILES name)
    aliases = load_drug_aliases()

    print("Merging...")
    rows = []
    n_alias_used = 0
    for i in trange(len(ref), desc="Total", leave=True):
        d         = ref["Drug Name"][i]
        cell      = ref["Cell Line Name"][i]
        tissue    = ref["Tissue"][i]
        sub_tissue= ref["Tissue Sub-type"][i]
        ic50      = ref["IC50"][i]

        # Resolve drug name: try direct match first, then alias
        smiles_key = d
        if d not in drug_dic and d in aliases:
            smiles_key = aliases[d]
            n_alias_used += 1

        if smiles_key in drug_dic and cell in mut_dic and cell in exp_dic:
            rows.append([d, cell, tissue, sub_tissue,
                         drug_dic[smiles_key],
                         exp_dic[cell].values,
                         mut_dic[cell].values,
                         ic50])

    df = pd.DataFrame(rows, columns=["Drug","Cell","Tissue","SubTissue",
                                     "Smiles","EXP","MUT","IC50"])
    print(f"Merged table: {len(df):,} rows  ({n_alias_used:,} rows used drug aliases)")
    return df


def stratified_split(df, n_bins=10, seed=42):
    """
    Stratified split by IC50 quantile bins.
      1. Test covers full IC50 range (10% per bin).
      2. No (Drug, Cell) pair leakage between train and test.
      3. Tissue proportion preserved automatically.
    """
    rng = np.random.RandomState(seed)
    df = df.copy()
    df["split"] = "train"
    df["_bin"]  = pd.qcut(df["IC50"], q=n_bins, labels=False, duplicates="drop")

    test_idx, valid_idx = [], []
    for _, bin_df in df.groupby("_bin"):
        n       = len(bin_df)
        n_test  = max(1, round(n * 0.10))
        n_valid = max(1, round(n * 0.10))
        shuffled = bin_df.sample(frac=1, random_state=int(rng.randint(0, 10000)))
        test_idx.extend(shuffled.index[:n_test].tolist())
        valid_idx.extend(shuffled.index[n_test:n_test + n_valid].tolist())

    df.loc[test_idx,  "split"] = "test"
    df.loc[valid_idx, "split"] = "valid"

    # Remove (Drug, Cell) pair leakage from test
    train_pairs = set(zip(df.loc[df["split"]=="train", "Drug"],
                          df.loc[df["split"]=="train", "Cell"]))
    leak = (df["split"] == "test") & \
           df.apply(lambda r: (r["Drug"], r["Cell"]) in train_pairs, axis=1)
    df.loc[leak, "split"] = "train"

    df.drop(columns=["_bin"], inplace=True)
    return df


def print_split_stats(df):
    counts = df["split"].value_counts()
    total  = len(df)
    print("\n=== Split sizes ===")
    for s in ["train", "valid", "test"]:
        n = counts.get(s, 0)
        print(f"  {s:<6}: {n:>6,}  ({100*n/total:.1f}%)")

    train = df[df["split"]=="train"]
    test  = df[df["split"]=="test"]
    train_pairs = set(zip(train["Drug"], train["Cell"]))
    test_pairs  = set(zip(test["Drug"],  test["Cell"]))
    leak = len(test_pairs & train_pairs)
    print(f"\n=== (Drug, Cell) leakage in test ===")
    print(f"  {leak} / {len(test_pairs)} pairs  ({100*leak/max(len(test_pairs),1):.1f}%)")

    print(f"\n=== IC50 range ===")
    for s in ["train", "valid", "test"]:
        sub = df[df["split"]==s]["IC50"]
        print(f"  {s:<6}: [{sub.min():.3f}, {sub.max():.3f}]  "
              f"mean={sub.mean():.3f}  std={sub.std():.3f}")


def main():
    if os.path.exists(OUTPUT_PATH):
        ans = input(f"{OUTPUT_PATH} already exists. Overwrite? [y/N]: ").strip().lower()
        if ans != "y":
            print("Aborted.")
            return

    df = build_input_table()
    df = stratified_split(df)
    print_split_stats(df)

    df.to_pickle(OUTPUT_PATH)
    print(f"\nSaved → {OUTPUT_PATH}  ({os.path.getsize(OUTPUT_PATH)/1e6:.1f} MB)")


if __name__ == "__main__":
    main()
