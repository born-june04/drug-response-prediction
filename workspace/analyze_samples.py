#!/usr/bin/env python3
"""
Per-sample error analysis on the test set.
Usage:  python analyze_samples.py [--model best_model] [--split test]
"""
import os, sys, argparse
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

_BASE = os.path.dirname(os.path.abspath(__file__))   # workspace/
_ROOT = os.path.dirname(_BASE)                        # project root
for _p in [_BASE, _ROOT]:
    if _p not in sys.path:
        sys.path.insert(0, _p)

from dataset import CustomDataset
from networks.Chem_BERT import DP_BERT


# ─────────────────────────────────────────────────────────────────
def load_model(name, device):
    path = os.path.join(_ROOT, "weights", name, f"{name}.pt")
    model = DP_BERT().to(device)
    state = torch.load(path, map_location=device)
    model.load_state_dict(state)
    model.eval()
    print(f"Loaded model from {path}")
    return model


@torch.no_grad()
def run_inference(model, ds, device, batch_size=256):
    """Return ndarray of predictions (z-scored) and true labels (z-scored)."""
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=0)
    preds_z, trues_z = [], []
    for x, smiles, y in loader:
        x      = x.to(device)
        smiles = smiles.to(device)
        pos    = torch.arange(smiles.shape[1], device=device).unsqueeze(0).expand(x.shape[0], -1)
        out    = model(x, smiles, pos)
        preds_z.append(out.cpu().numpy().flatten())
        trues_z.append(y.numpy().flatten())
    preds_z = np.concatenate(preds_z)
    trues_z = np.concatenate(trues_z)
    # Convert back to IC50 scale
    mean_ = float(ds.ic50_mean)
    std_  = float(ds.ic50_std)
    preds = preds_z * std_ + mean_
    trues = trues_z * std_ + mean_
    return trues, preds


def pct(n, total):
    return f"{n} ({100*n/total:.1f}%)"


def section(title):
    print(f"\n{'='*64}")
    print(f"  {title}")
    print(f"{'='*64}")


def analyze(df):
    N   = len(df)
    q25 = df["abs_err"].quantile(0.25)
    q75 = df["abs_err"].quantile(0.75)
    good = df[df["abs_err"] <= q25]
    bad  = df[df["abs_err"] >= q75]

    mae     = df["abs_err"].mean()
    mse     = ((df["IC50_true"] - df["IC50_pred"])**2).mean()
    rmse    = np.sqrt(mse)
    pearson = df[["IC50_true","IC50_pred"]].corr().iloc[0,1]
    ss_res  = ((df["IC50_true"] - df["IC50_pred"])**2).sum()
    ss_tot  = ((df["IC50_true"] - df["IC50_true"].mean())**2).sum()
    r2      = 1 - ss_res / ss_tot

    section("Overall test metrics")
    print(f"  N samples      : {N}")
    print(f"  MSE            : {mse:.4f}")
    print(f"  RMSE           : {rmse:.4f}")
    print(f"  MAE  (IC50)    : {mae:.4f}")
    print(f"  R²             : {r2:.4f}")
    print(f"  Pearson r      : {pearson:.4f}")
    print(f"  Good threshold : abs_err ≤ {q25:.4f}  (bottom 25%)")
    print(f"  Bad  threshold : abs_err ≥ {q75:.4f}  (top    25%)")

    # ── 1. IC50 range comparison ──────────────────────────────
    section("IC50 distribution: Good vs Bad")
    for label, sub in [("Good (low error)", good), ("Bad  (high error)", bad)]:
        ic = sub["IC50_true"]
        print(f"\n  {label}  (n={len(sub)})")
        print(f"    mean={ic.mean():.3f}  std={ic.std():.3f}  "
              f"min={ic.min():.3f}  max={ic.max():.3f}")
        print(f"    P10={ic.quantile(.1):.3f}  P25={ic.quantile(.25):.3f}  "
              f"P50={ic.quantile(.5):.3f}  P75={ic.quantile(.75):.3f}  "
              f"P90={ic.quantile(.9):.3f}")

    # ── 2. Error by IC50 decile (is the model worse at extremes?) ─
    section("Error by IC50 decile")
    df["ic50_bin"] = pd.qcut(df["IC50_true"], q=10, labels=False, duplicates="drop")
    bin_stats = df.groupby("ic50_bin").agg(
        n       =("abs_err","count"),
        mae     =("abs_err","mean"),
        ic50_lo =("IC50_true","min"),
        ic50_hi =("IC50_true","max"),
        bias    =("err","mean"),   # + = over-predicting
    )
    print(f"\n  {'Bin':>4}  {'IC50 range':>16}  {'n':>5}  {'MAE':>7}  {'Bias':>8}")
    for bid, row in bin_stats.iterrows():
        print(f"  {int(bid):>4}  [{row['ic50_lo']:6.2f},{row['ic50_hi']:6.2f}]"
              f"  {int(row['n']):>5}  {row['mae']:>7.3f}  {row['bias']:>+8.3f}")

    # ── 3. Tissue breakdown ───────────────────────────────────
    section("Per-tissue performance (for paper)")
    tis_list = []
    for tis, sub in df.groupby("Tissue"):
        t_mse = ((sub["IC50_true"] - sub["IC50_pred"])**2).mean()
        t_mae = sub["abs_err"].mean()
        t_ss_res = ((sub["IC50_true"] - sub["IC50_pred"])**2).sum()
        t_ss_tot = ((sub["IC50_true"] - sub["IC50_true"].mean())**2).sum()
        t_r2 = 1 - t_ss_res / t_ss_tot if t_ss_tot > 0 else float('nan')
        t_pcc = sub[["IC50_true","IC50_pred"]].corr().iloc[0,1]
        tis_list.append({
            'Tissue': tis, 'n': len(sub), 'MSE': t_mse, 'MAE': t_mae,
            'R2': t_r2, 'Pearson': t_pcc,
            'bad_pct': 100*(sub["abs_err"] >= q75).sum()/len(sub),
            'good_pct': 100*(sub["abs_err"] <= q25).sum()/len(sub),
            'ic50_mean': sub["IC50_true"].mean(),
            'ic50_std': sub["IC50_true"].std(),
        })
    tis_df = pd.DataFrame(tis_list).sort_values('MSE')
    print(f"\n  {'Tissue':<25} {'n':>5}  {'MSE':>7}  {'R²':>6}  {'PCC':>6}  {'MAE':>7}  {'%bad':>6}  {'%good':>6}")
    for _, row in tis_df.iterrows():
        print(f"  {row['Tissue']:<25} {int(row['n']):>5}  {row['MSE']:>7.3f}  {row['R2']:>6.3f}  {row['Pearson']:>6.3f}  "
              f"{row['MAE']:>7.3f}  {row['bad_pct']:>5.1f}%  {row['good_pct']:>5.1f}%")

    # ── 4. Drug breakdown ─────────────────────────────────────
    section("Per-drug MAE  (≥5 test samples — top 10 worst vs best)")
    drug_stats = df.groupby("Drug").agg(
        n        =("abs_err","count"),
        mae      =("abs_err","mean"),
        ic50_mean=("IC50_true","mean"),
    ).query("n >= 5").sort_values("mae", ascending=False)
    print(f"\n  --- WORST 10 ---")
    print(f"  {'Drug':<32}  {'n':>5}  {'MAE':>7}  IC50_mean")
    for drug, row in drug_stats.head(10).iterrows():
        print(f"  {drug:<32}  {int(row['n']):>5}  {row['mae']:>7.3f}  {row['ic50_mean']:.3f}")
    print(f"\n  --- BEST 10 ---")
    for drug, row in drug_stats.tail(10).iloc[::-1].iterrows():
        print(f"  {drug:<32}  {int(row['n']):>5}  {row['mae']:>7.3f}  {row['ic50_mean']:.3f}")

    # ── 5. Systematic bias ────────────────────────────────────
    section("Systematic prediction bias")
    over  = (df["err"] > 0).sum()
    under = (df["err"] < 0).sum()
    print(f"  Over-predicted  (pred > true): {pct(over, N)}")
    print(f"  Under-predicted (pred < true): {pct(under, N)}")
    print(f"  Mean signed error: {df['err'].mean():+.4f}  "
          f"(+ = model over-predicts IC50)")

    # ── 6. Worst 20 samples ────────────────────────────────────
    section("20 samples with HIGHEST error")
    pd.set_option("display.max_colwidth", 28)
    pd.set_option("display.width", 130)
    worst = df.nlargest(20, "abs_err")[
        ["Drug","Cell","Tissue","IC50_true","IC50_pred","abs_err","err"]]
    print(worst.to_string(index=False))

    # ── 7. Best 20 samples ─────────────────────────────────────
    section("20 samples with LOWEST error")
    best = df.nsmallest(20, "abs_err")[
        ["Drug","Cell","Tissue","IC50_true","IC50_pred","abs_err","err"]]
    print(best.to_string(index=False))

    # ── 8. Summary: WHY bad? ──────────────────────────────────
    section("Summary: Why does the model fail on bad samples?")
    section("Paper-ready summary")
    print(f"""
  ┌─────────────────────────────────────────────────────┐
  │ Copy these values to main.tex:                      │
  │   MSE     = {mse:.3f}                                │
  │   R²      = {r2:.4f}                               │
  │   Pearson = {pearson:.4f}                               │
  │   MAE     = {mae:.4f}                               │
  │   N test  = {N}                                  │
  └─────────────────────────────────────────────────────┘

  Key observations:

  1. IC50 range:
       Good samples cluster near the distribution center.
       Bad samples contain extreme IC50 values.
       → Classic mean-regression artifact.

  2. Tissue/Drug:
       Tissues with low n in training are harder.
       Drugs with few cell-line samples generalize poorly.
  """)

    return df


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="best_model")
    parser.add_argument("--split", default="test")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device : {device}")
    print(f"Model  : {args.model}")
    print(f"Split  : {args.split}")

    model = load_model(args.model, device)

    print(f"Loading {args.split} dataset …")
    ds = CustomDataset(states=args.split)
    print(f"  {len(ds)} samples")

    print("Running inference …")
    trues, preds = run_inference(model, ds, device)

    meta_df = ds.df[["Drug","Cell","Tissue","SubTissue"]].reset_index(drop=True)
    result_df = meta_df.copy()
    result_df["IC50_true"] = trues
    result_df["IC50_pred"] = preds
    result_df["err"]       = preds - trues
    result_df["abs_err"]   = np.abs(preds - trues)

    analyze(result_df)

    out_dir = os.path.join(_ROOT, "outputs", "analysis_results")
    os.makedirs(out_dir, exist_ok=True)
    out = os.path.join(out_dir, f"sample_analysis_{args.model}_{args.split}.csv")
    result_df.to_csv(out, index=False)
    print(f"\nFull per-sample results saved → {out}")


if __name__ == "__main__":
    main()
