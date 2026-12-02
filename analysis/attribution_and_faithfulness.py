#!/usr/bin/env python3
"""
Fixed-Checkpoint Attribution, Faithfulness, Stability & Biological Validation
=============================================================================
Computes the interpretability diagnostics reported in Figure 3A, Table S12,
and Figure S4 for a trained cross-attention checkpoint (no further optimization):
  1. Frozen weighting-control contrasts (matched, uniform, tissue-permuted,
     gene-shuffled, and 5 random tissue-profile draws) with crossed-cluster
     bootstrap 95% CIs (2,000 resamples).
  2. Input-gradient saliency across drugs and prespecified reference cells
     (chain rule through fixed tissue weights to unweighted expression).
  3. Local attribution stability under 1% Gaussian expression perturbations
     (top-100 Jaccard overlap across 3 draws).
  4. Gene-masking faithfulness (replacing top 180 saliency genes vs. 5 random
     same-size masks among nonzero-weight genes with tissue median expression).
  5. Direct drug-target recovery (rank percentiles + 5,000-draw label permutation)
     and mechanism-of-action (MoA) cosine clustering (5,000-draw permutation).
"""

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.stats import rankdata

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from experiments.stage_runner import encode_smiles
from src.data.dataset import Vocab
from src.models.ablation_model import TissueDrugModel


def write_json(path: Path, obj):
    path.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n")


def parse_args():
    parser = argparse.ArgumentParser(description="Run attribution stability, faithfulness, and target/MoA validation")
    parser.add_argument("--checkpoint", type=Path, required=True, help="Trained TissueDrugModel cross_attention checkpoint (.pt)")
    parser.add_argument("--manifest", type=Path, default=ROOT_DIR / "data/gtex_baseline_split_manifest.csv")
    parser.add_argument("--features-json", type=Path, default=ROOT_DIR / "data/features.json")
    parser.add_argument("--raw-expression", type=Path, default=ROOT_DIR / "data/raw_expression.csv")
    parser.add_argument("--weighted-expression", type=Path, default=ROOT_DIR / "data/gtex_expression.csv")
    parser.add_argument("--mutation", type=Path, default=ROOT_DIR / "data/ccle_mut_beforeROKU.csv")
    parser.add_argument("--tissue-weights", type=Path, default=ROOT_DIR / "data/tissue_gene_weights_6tissues.csv")
    parser.add_argument("--target-catalogue", type=Path, default=ROOT_DIR / "data/gdsc_target_catalogue.json")
    parser.add_argument("--output-dir", type=Path, default=ROOT_DIR / "outputs/attribution_diagnostics")
    parser.add_argument("--seed", type=int, default=20260928)
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    return parser.parse_args()


def load_gene_matrix(path: Path, cells, genes):
    df = pd.read_csv(path)
    if df.columns[3:].tolist() != genes:
        raise ValueError(f"Gene column order mismatch in {path}")
    return df.set_index(df.columns[1]).loc[cells, genes].to_numpy(np.float32)


def main():
    args = parse_args()
    out_dir = args.output_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device)

    rng = np.random.default_rng(args.seed)
    torch.manual_seed(args.seed)
    torch.set_num_threads(2)
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False

    checkpoint_hash = hashlib.sha256(args.checkpoint.read_bytes()).hexdigest()

    order = json.loads(args.features_json.read_text())
    genes = order["expression"]
    cells = order["cell_order"]
    drugs = order["drug_order"]
    ng = len(genes)

    manifest = pd.read_csv(args.manifest)
    tr = manifest[manifest["split"].eq("train")].copy()
    te = manifest[manifest["split"].eq("test")].copy().sort_values("source_row")
    assert set(zip(tr["Drug Name"], tr["Cell Line Name"])).isdisjoint(
        set(zip(te["Drug Name"], te["Cell Line Name"]))
    ), "Train/test pair leakage detected"

    raw = load_gene_matrix(args.raw_expression, cells, genes)
    weighted = load_gene_matrix(args.weighted_expression, cells, genes)
    mut = load_gene_matrix(args.mutation, cells, genes)

    wtab = pd.read_csv(args.tissue_weights, index_col=0).loc[:, genes]
    tissues = sorted(wtab.index)
    rawmeta = pd.read_csv(args.raw_expression, usecols=[0, 1])
    cell_tissue = rawmeta.set_index(rawmeta.columns[1])[rawmeta.columns[0]].str.title().reindex(cells)
    weight_mat = np.stack([wtab.loc[t].values for t in cell_tissue]).astype(np.float32)
    assert np.allclose(raw * weight_mat, weighted, rtol=2e-5, atol=2e-5)

    # Tokenize drug SMILES
    vocab = Vocab()
    tok = np.zeros((len(drugs), 188), dtype=np.int64)
    smiles_map = manifest.drop_duplicates("Drug Name").set_index("Drug Name")["canonicalsmiles"]
    for i, drug in enumerate(drugs):
        ids = [vocab.start_index] + encode_smiles(smiles_map[drug], vocab, "atom_aware")[:186] + [vocab.end_index]
        tok[i, : len(ids)] = ids

    # Load frozen cross-attention model
    model = TissueDrugModel(stage="cross_attention").to(device)
    model.load_state_dict(torch.load(args.checkpoint, map_location="cpu")["model"])
    model.eval()
    if hasattr(torch.backends, "mha"):
        torch.backends.mha.set_fastpath_enabled(False)

    token_tensor = torch.from_numpy(tok).to(device)

    def forward(xx, drug_indices):
        tt = token_tensor[torch.as_tensor(drug_indices, device=device)]
        tt = tt[:, : int(tt.ne(0).sum(1).max())]
        return model(xx, tt)

    @torch.no_grad()
    def predict(xx, cell_indices, drug_indices):
        preds = []
        for st in range(0, len(cell_indices), 64):
            batch_x = torch.from_numpy(xx[cell_indices[st : st + 64]]).to(device)
            preds.extend(forward(batch_x, drug_indices[st : st + 64]).cpu().numpy().tolist())
        return np.array(preds)

    def normmatch(mat):
        scale = np.linalg.norm(weighted, axis=1) / (np.linalg.norm(mat, axis=1) + 1e-20)
        return mat * scale[:, None]

    # 1. Frozen weighting-control contrasts with crossed-cluster bootstrap
    y = te["IC50"].values
    ci = te["cell_index"].values
    di = te["drug_index"].values
    cycle = {t: tissues[(i + 1) % len(tissues)] for i, t in enumerate(tissues)}
    expr_conditions = {
        "matched": weighted,
        "uniform": normmatch(raw),
        "tissue_permuted": normmatch(raw * np.stack([wtab.loc[cycle[t]].values for t in cell_tissue])),
        "gene_shuffled": normmatch(raw * weight_mat[:, rng.permutation(ng)]),
    }
    for rep in range(5):
        rand_t = [rng.choice([t for t in tissues if t != own]) for own in cell_tissue]
        expr_conditions[f"random_profile_{rep}"] = normmatch(
            raw * np.stack([wtab.loc[t].values for t in rand_t])
        )

    preds, perf = {}, []
    for name, exp_mat in expr_conditions.items():
        pr = predict(np.concatenate([exp_mat, mut], axis=1).astype(np.float32), ci, di)
        preds[name] = pr
        mse = float(np.mean((y - pr) ** 2))
        perf.append(
            dict(
                condition=name,
                n=len(y),
                MSE=mse,
                R2=float(1.0 - mse / np.var(y)),
                Pearson_r=float(np.corrcoef(y, pr)[0, 1]),
            )
        )
    pd.DataFrame(perf).to_csv(out_dir / "prediction_metrics.csv", index=False)

    losses = {k: (p - y) ** 2 for k, p in preds.items() if not k.startswith("random_profile_")}
    losses["random_profile_mean"] = np.mean(
        [(p - y) ** 2 for k, p in preds.items() if k.startswith("random_profile_")], axis=0
    )

    contrasts = []
    brng = np.random.default_rng(args.seed + 1)
    ctrl_keys = [k for k in losses if k != "matched"]
    for tissue, ix in [("ALL", np.arange(len(y)))] + [
        (t, np.where(te["Tissue"].values == t)[0]) for t in sorted(te["Tissue"].unique())
    ]:
        sub = te.iloc[ix]
        dix = pd.factorize(sub["Drug Name"])[0]
        cix = pd.factorize(sub["Cell Line Name"])[0]
        nd, nc = dix.max() + 1, cix.max() + 1
        delta = np.stack([losses[k][ix] - losses["matched"][ix] for k in ctrl_keys])
        boot = []
        for _ in range(2000):
            mult = brng.multinomial(nd, np.ones(nd) / nd)[dix] * brng.multinomial(nc, np.ones(nc) / nc)[cix]
            if mult.sum():
                boot.append(delta @ mult / mult.sum())
        lo, hi = np.quantile(boot, [0.025, 0.975], axis=0)
        for j, k in enumerate(ctrl_keys):
            contrasts.append(
                dict(
                    tissue=tissue,
                    control=k,
                    n=len(ix),
                    matched_MSE=float(losses["matched"][ix].mean()),
                    control_MSE=float(losses[k][ix].mean()),
                    delta=float(delta[j].mean()),
                    ci_low=float(lo[j]),
                    ci_high=float(hi[j]),
                )
            )
    pd.DataFrame(contrasts).to_csv(out_dir / "tissue_contrasts.csv", index=False)

    # 2. Input-gradient saliency, perturbation stability, and masking faithfulness
    crng = np.random.default_rng(args.seed + 2)
    refs = []
    for tissue in tissues:
        eligible = sorted(tr.loc[tr["Tissue"].str.title().eq(tissue), "Cell Line Name"].unique())
        refs.append(str(crng.choice(eligible)))
    ref_ci = np.array([cells.index(c) for c in refs])
    context = pd.DataFrame(
        [
            dict(drug=d, drug_index=j, cell=c, cell_index=int(cc), tissue=t)
            for j, d in enumerate(drugs)
            for c, cc, t in zip(refs, ref_ci, tissues)
        ]
    )
    context.to_csv(out_dir / "attribution_contexts.csv", index=False)

    cx = context["cell_index"].values
    dx = context["drug_index"].values
    nr = len(context)
    base = np.concatenate([weighted, mut], axis=1).astype(np.float32)
    scores = np.empty((nr, ng), np.float32)
    base_pred = np.empty(nr)
    stability, mask_results = [], []

    noise_sd = raw[np.unique(tr["cell_index"])].std(0)
    medians = np.stack(
        [
            np.median(raw[np.unique(tr.loc[tr["Tissue"].str.title().eq(t), "cell_index"])], axis=0)
            for t in cell_tissue
        ]
    )
    arng = np.random.default_rng(args.seed + 3)

    for st in range(0, nr, 32):
        stop = min(st + 32, nr)
        ids, dd = cx[st:stop], dx[st:stop]
        x_t = torch.tensor(base[ids], device=device, requires_grad=True)
        pred = forward(x_t, dd)
        grad = torch.autograd.grad(pred.sum(), x_t)[0][:, :ng].detach().cpu().numpy() * weight_mat[ids]
        sal = np.abs(grad)
        scores[st:stop] = sal
        base_pred[st:stop] = pred.detach().cpu().numpy()
        ind = np.argsort(-sal, axis=1, kind="stable")
        top100 = ind[:, :100]

        # Perturbation stability (3 draws of 1% Gaussian noise)
        for rep in range(3):
            raw_noise = arng.normal(size=(len(ids), ng)).astype(np.float32) * noise_sd[None] * 0.01
            nx = base[ids].copy()
            nx[:, :ng] += raw_noise * weight_mat[ids]
            nt = torch.tensor(nx, device=device, requires_grad=True)
            npred = forward(nt, dd)
            ngrad = torch.autograd.grad(npred.sum(), nt)[0][:, :ng].detach().cpu().numpy() * weight_mat[ids]
            ni = np.argsort(-np.abs(ngrad), axis=1, kind="stable")[:, :100]
            for j in range(len(ids)):
                inter = len(set(top100[j]) & set(ni[j]))
                stability.append(
                    dict(
                        context=st + j,
                        drug=drugs[dd[j]],
                        tissue=context.iloc[st + j]["tissue"],
                        draw=rep,
                        top100_jaccard=inter / (200 - inter),
                        prediction_change=float(abs(npred[j].item() - base_pred[st + j])),
                    )
                )

        # Masking faithfulness (top-180 genes vs. 5 random masks among nonzero-weight genes)
        for rep in range(6):
            nx = base[ids].copy()
            for j, c in enumerate(ids):
                chosen = ind[j, :180] if rep == 0 else arng.choice(np.where(weight_mat[c] > 0)[0], size=180, replace=False)
                nx[j, chosen] = medians[c, chosen] * weight_mat[c, chosen]
            with torch.no_grad():
                mp = forward(torch.tensor(nx, device=device), dd).cpu().numpy()
            for j in range(len(ids)):
                mask_results.append(
                    dict(
                        context=st + j,
                        drug=drugs[dd[j]],
                        tissue=context.iloc[st + j]["tissue"],
                        mask="top" if rep == 0 else "random",
                        draw=rep,
                        absolute_prediction_change=float(abs(mp[j] - base_pred[st + j])),
                    )
                )

    pd.DataFrame(stability).to_csv(out_dir / "attribution_stability.csv", index=False)
    pd.DataFrame(mask_results).to_csv(out_dir / "masking_faithfulness.csv", index=False)

    # 3. Direct drug-target recovery & MoA clustering permutation tests
    avg = scores.reshape(len(drugs), len(tissues), ng).mean(1)
    percentile = np.stack([(rankdata(s, method="average") - 0.5) / ng for s in avg])
    catalog = json.loads(args.target_catalogue.read_text())
    rec = {r["drug_name"]: r for r in catalog["records"]}
    gene_idx = {g: i for i, g in enumerate(genes)}

    targets, target_sets, included = [], [], []
    for i, d in enumerate(drugs):
        gs = sorted(set(g for g in rec[d]["exact_gene_tokens"] if g in gene_idx))
        if gs:
            included.append(i)
            target_sets.append([gene_idx[g] for g in gs])
        for g in gs:
            targets.append(
                dict(
                    drug=d,
                    gene=g,
                    rank_percentile=float(percentile[i, gene_idx[g]]),
                    top5=bool(percentile[i, gene_idx[g]] >= 0.95),
                    pathway=rec[d]["pathway"],
                )
            )
    pd.DataFrame(targets).to_csv(out_dir / "direct_target_ranks.csv", index=False)

    perm_rng = np.random.default_rng(args.seed + 4)
    target_stat = float(np.mean([percentile[i, g].mean() for i, g in zip(included, target_sets)]))
    target_null = [
        float(np.mean([percentile[i, target_sets[j]].mean() for i, j in zip(included, perm_rng.permutation(len(included)))]))
        for _ in range(5000)
    ]

    pathways = np.array([rec[d]["pathway"] for d in drugs])
    keep = np.where(~np.isin(pathways, ["Other", "Unclassified"]))[0]
    normed = avg[keep].astype(np.float64)
    normed /= np.maximum(np.linalg.norm(normed, axis=1, keepdims=True), 1e-30)
    sim = normed @ normed.T
    ii, jj = np.triu_indices(len(keep), 1)
    ss = sim[ii, jj]
    labels = pathways[keep]

    def mech_stat(lbl):
        same = lbl[ii] == lbl[jj]
        return float(ss[same].mean() - ss[~same].mean())

    ms = mech_stat(labels)
    mn = [mech_stat(perm_rng.permutation(labels)) for _ in range(5000)]

    md = pd.DataFrame(mask_results)
    ma = md.groupby(["drug", "mask"])["absolute_prediction_change"].mean().unstack()
    mask_delta = ma["top"] - ma["random"]
    ci_mask = np.quantile(
        [perm_rng.choice(mask_delta.values, len(mask_delta), replace=True).mean() for _ in range(2000)],
        [0.025, 0.975],
    )
    stab = pd.DataFrame(stability).groupby("drug")["top100_jaccard"].mean()

    summary = dict(
        checkpoint_sha256=checkpoint_hash,
        test_rows=len(te),
        attribution_drugs=len(drugs),
        reference_cells=refs,
        attribution_contexts=nr,
        top100_jaccard_mean=float(stab.mean()),
        top100_jaccard_median=float(stab.median()),
        top_mask_mean=float(ma["top"].mean()),
        random_mask_mean=float(ma["random"].mean()),
        mask_delta=float(mask_delta.mean()),
        mask_delta_ci=ci_mask.tolist(),
        target_drugs=len(included),
        target_pairs=len(targets),
        target_mean_percentile=target_stat,
        target_null_mean=float(np.mean(target_null)),
        target_permutation_p=float((1 + sum(x >= target_stat for x in target_null)) / 5001),
        target_top5_count=int(pd.DataFrame(targets)["top5"].sum()),
        mechanism_drugs=len(keep),
        mechanism_groups=len(set(labels)),
        within_minus_between_cosine=ms,
        mechanism_permutation_p=float((1 + sum(x >= ms for x in mn)) / 5001),
    )
    write_json(out_dir / "attribution_diagnostics_summary.json", summary)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
