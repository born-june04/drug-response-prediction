#!/usr/bin/env python3
"""
Transcriptional Co-Expression & Regulator Redundancy Analysis (Table S11)
=========================================================================
Evaluates within-tissue and pooled within-tissue rank correlations between core
biomarker regulators (SLFN11, ABCB1) and all 17,915 expressed genes across
training cell lines (no drug-response values used).
"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata

ROOT_DIR = Path(__file__).resolve().parents[1]


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def parse_args():
    parser = argparse.ArgumentParser(description="Compute within-tissue transcriptional redundancy for SLFN11 and ABCB1")
    parser.add_argument("--raw-expression", type=Path, default=ROOT_DIR / "data/raw_expression.csv")
    parser.add_argument("--manifest", type=Path, default=ROOT_DIR / "data/gtex_baseline_split_manifest.csv")
    parser.add_argument("--features-json", type=Path, default=ROOT_DIR / "data/features.json")
    parser.add_argument("--anchors", nargs="+", default=["SLFN11", "ABCB1"])
    parser.add_argument("--output-dir", type=Path, default=ROOT_DIR / "outputs/regulator_redundancy")
    return parser.parse_args()


def main():
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    meta = pd.read_csv(args.manifest, usecols=["split", "Cell Line Name", "Tissue"])
    meta = meta[meta["split"].eq("train")][["Cell Line Name", "Tissue"]].drop_duplicates()

    expr_df = pd.read_csv(args.raw_expression)
    genes = expr_df.columns[3:].tolist()
    order = json.loads(args.features_json.read_text())
    if genes != order["expression"]:
        raise ValueError("Expression gene order does not match features.json")

    expr_df = expr_df.set_index(expr_df.columns[1]).loc[meta["Cell Line Name"], genes]
    if not np.isfinite(expr_df.to_numpy()).all():
        raise ValueError("Non-finite expression values detected")

    rows, pooled, summaries = [], [], []
    genes_arr = np.array(genes)

    def record(cor, n, context, anchor, valid_tissues=None):
        for j, g in enumerate(genes):
            rows.append(
                {
                    "anchor": anchor,
                    "gene": g,
                    "context": context,
                    "cells": int(n[j]) if np.ndim(n) else int(n),
                    "correlation": float(cor[j]) if np.isfinite(cor[j]) else None,
                    "status": "ok" if np.isfinite(cor[j]) else "constant_or_insufficient",
                    "valid_tissues": int(valid_tissues[j]) if valid_tissues is not None else None,
                }
            )
        vals = np.abs(cor[(genes_arr != anchor) & np.isfinite(cor)])
        summaries.append(
            {
                "anchor": anchor,
                "context": context,
                "defined_nonself_genes": int(len(vals)),
                "absolute_correlation_quantiles": dict(
                    zip(["min", "median", "q90", "q95", "q99", "max"], map(float, np.quantile(vals, [0, 0.5, 0.9, 0.95, 0.99, 1.0])))
                ),
            }
        )

    for tissue in sorted(meta["Tissue"].unique()):
        names = meta.loc[meta["Tissue"].eq(tissue), "Cell Line Name"]
        v = expr_df.loc[names].to_numpy()
        z = rankdata(v, axis=0, method="average")
        z -= z.mean(0)
        sd = z.std(0)
        z = np.divide(z, sd, out=np.full_like(z, np.nan), where=sd > 0)
        pooled.append(z)
        for anchor in args.anchors:
            a = z[:, genes.index(anchor)]
            cor = np.mean(z * a[:, None], axis=0)
            record(cor, len(z), tissue, anchor)

    z_all = np.concatenate(pooled)
    for anchor in args.anchors:
        a = z_all[:, genes.index(anchor)]
        valid = np.isfinite(z_all) & np.isfinite(a[:, None])
        n = valid.sum(0)
        zz = np.where(valid, z_all, 0.0)
        aa = np.where(valid, a[:, None], 0.0)
        numer = (zz * aa).sum(0)
        den = np.sqrt((zz**2).sum(0) * (aa**2).sum(0))
        cor = np.divide(numer, den, out=np.full(len(genes), np.nan), where=(den > 0) & (n > 1))
        vt = np.array([np.isfinite(t).all(0) & np.isfinite(t[:, genes.index(anchor)]).all() for t in pooled]).sum(0)
        record(cor, n, "pooled_within_tissue", anchor, vt)

    csv_path = args.output_dir / "regulator_redundancy.csv"
    pd.DataFrame(rows).to_csv(csv_path, index=False)

    report = {
        "source_sha256": sha256(args.raw_expression),
        "manifest_sha256": sha256(args.manifest),
        "training_cells": int(len(meta)),
        "genes": int(len(genes)),
        "rows": int(len(rows)),
        "response_values_used": False,
        "constant_tissues_excluded_pairwise_from_pooled": True,
        "summary": summaries,
    }
    json_path = args.output_dir / "regulator_redundancy_complete.json"
    json_path.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps([s for s in summaries if s["context"] == "pooled_within_tissue"], indent=2))


if __name__ == "__main__":
    main()
