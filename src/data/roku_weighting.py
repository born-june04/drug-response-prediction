"""ROKU tissue-specific gene weight normalization utilities.

Implements absolute nonzero min-max normalization used to transform ROKU outlier
scores into bounded tissue-specific gene weights while preserving exact zeros.
"""
import numpy as np


def normalize_nonzero_rows(values, floor=1e-4, constant_policy='raise'):
    """Apply row-wise absolute nonzero min-max normalization onto [floor, 1.0].

    Exact zeros remain zero.
    """
    values = np.asarray(values, dtype=np.float64)
    if values.ndim != 2 or not np.isfinite(values).all():
        raise ValueError('Expected a finite 2D matrix')
    if not 0 <= floor < 1:
        raise ValueError('floor must be in [0, 1)')
    if constant_policy not in {'raise', 'nan'}:
        raise ValueError('Unknown constant policy')
    result = np.zeros_like(values)
    for i, row in enumerate(values):
        nonzero = row != 0
        v = np.abs(row[nonzero])
        if not len(v):
            continue
        span = v.max() - v.min()
        if span == 0:
            if constant_policy == 'raise':
                raise ValueError(f'Undefined min-max normalization in row {i}')
            result[i, nonzero] = np.nan
        else:
            result[i, nonzero] = (v - v.min()) / span * (1.0 - floor) + floor
    return result


def compute_cell_weighted_expression(expression, roku_gene_by_cell, floor=1e-4):
    """Apply cell-level ROKU weights (genes x cells) to expression (cells x genes)."""
    expression = np.asarray(expression, dtype=np.float64)
    scores = np.asarray(roku_gene_by_cell, dtype=np.float64)
    if expression.shape != scores.T.shape:
        raise ValueError('Expected expression (cells x genes) and ROKU scores (genes x cells)')
    weights = normalize_nonzero_rows(scores.T, floor=floor)
    return expression * weights


def compute_gtex_tissue_weights(roku_gene_by_tissue, floor=1e-2, constant_policy='nan'):
    """Normalize gene-by-tissue GTEx ROKU scores across tissues onto [floor, 1.0]."""
    return normalize_nonzero_rows(roku_gene_by_tissue, floor=floor, constant_policy=constant_policy)

