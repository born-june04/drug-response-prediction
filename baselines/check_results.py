#!/usr/bin/env python3
"""
Read existing baseline results and print metrics.
Also generates a comparison figure for the paper.
"""
import os
import sys
import numpy as np

results_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'results')

# Read available results
models = {
    'Ridge': 'ridge_results.npz',
    'WGRMF': 'wgrmf_results.npz',
    'Simple MLP': 'mlp_results.npz',
    'GraphDRP': 'graphdrp_results.npz',
    'DeepTTA': 'deeptta_results.npz',
}

print("=" * 70)
print("  Available Baseline Results")
print("=" * 70)

for name, fname in models.items():
    fpath = os.path.join(results_dir, fname)
    if os.path.exists(fpath):
        data = np.load(fpath, allow_pickle=True)
        print(f"\n  {name}:")
        for k in data.keys():
            v = data[k]
            if v.ndim == 0:
                print(f"    {k}: {float(v):.6f}")
            else:
                print(f"    {k}: shape={v.shape}")
    else:
        print(f"\n  {name}: [NOT YET AVAILABLE]")

print("\n" + "=" * 70)
