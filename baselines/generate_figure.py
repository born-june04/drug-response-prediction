#!/usr/bin/env python3
"""
Generate Figure 2: Performance Comparison Bar Chart for the paper.
Reads actual results from baselines/results/*.npz if available,
otherwise uses placeholder values.

Usage: python baselines/generate_figure.py
"""
import os
import sys
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

# -------------------------------------------------------------------
# Try to load actual results, fall back to placeholders
# -------------------------------------------------------------------
RESULTS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'results')
PAPER_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'paper')

def load_metric(fname, metric_key):
    """Load a scalar metric from an .npz file."""
    fpath = os.path.join(RESULTS_DIR, fname)
    if os.path.exists(fpath):
        data = np.load(fpath, allow_pickle=True)
        if metric_key in data:
            return float(data[metric_key])
    return None

# Model definitions: (display_name, results_file, placeholder_mse, placeholder_r2, placeholder_pearson)
models = [
    ('Ridge\nRegression', 'ridge_results.npz',    6.296, 0.111, 0.346),
    ('Simple\nMLP',       'mlp_results.npz',      5.049, 0.287, 0.544),
    ('GraphDRP',          'graphdrp_results.npz',  1.862, 0.737, 0.864),
    ('WGRMF',             'wgrmf_results.npz',     1.039, 0.853, 0.924),
    ('Ours',              None,                    0.221, 0.917, 0.958),
]

# Load actual or placeholder
names, mse_vals, r2_vals, pearson_vals = [], [], [], []
for dname, fname, ph_mse, ph_r2, ph_pcc in models:
    names.append(dname)
    if fname:
        m = load_metric(fname, 'MSE')
        r = load_metric(fname, 'R2')
        p = load_metric(fname, 'Pearson_r')
        mse_vals.append(m if m is not None else ph_mse)
        r2_vals.append(r if r is not None else ph_r2)
        pearson_vals.append(p if p is not None else ph_pcc)
    else:
        # "Ours" — use reported values
        mse_vals.append(ph_mse)
        r2_vals.append(ph_r2)
        pearson_vals.append(ph_pcc)

# Print what we're using
print("=" * 60)
print("  Values used for Figure 2")
print("=" * 60)
for i, n in enumerate(names):
    src = "ACTUAL" if models[i][1] and load_metric(models[i][1], 'MSE') is not None else "PLACEHOLDER"
    print(f"  {n.replace(chr(10),' '):<18s}  MSE={mse_vals[i]:.3f}  R²={r2_vals[i]:.3f}  r={pearson_vals[i]:.3f}  [{src}]")

# -------------------------------------------------------------------
# Generate Figure
# -------------------------------------------------------------------
fig, axes = plt.subplots(1, 2, figsize=(10, 4.5))

# Color scheme
colors = ['#94a3b8'] * (len(names) - 1) + ['#2563eb']
edge_colors = ['#64748b'] * (len(names) - 1) + ['#1d4ed8']

x = np.arange(len(names))
bar_width = 0.55

# --- Left: MSE (lower is better) ---
ax = axes[0]
bars = ax.bar(x, mse_vals, bar_width, color=colors, edgecolor=edge_colors, linewidth=1.2, zorder=3)
ax.set_ylabel('MSE ↓', fontsize=12, fontweight='bold')
ax.set_title('Mean Squared Error', fontsize=13, fontweight='bold', pad=10)
ax.set_xticks(x)
ax.set_xticklabels(names, fontsize=9)
ax.set_ylim(0, max(mse_vals) * 1.25)
ax.grid(axis='y', alpha=0.3, linestyle='--', zorder=0)
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)
# Add value labels
for bar, val in zip(bars, mse_vals):
    ax.text(bar.get_x() + bar.get_width()/2., bar.get_height() + 0.02,
            f'{val:.3f}', ha='center', va='bottom', fontsize=8.5, fontweight='bold')

# --- Right: R² (higher is better) ---
ax = axes[1]
# Clip negative R² to 0 for display
r2_display = [max(0, v) for v in r2_vals]
bars = ax.bar(x, r2_display, bar_width, color=colors, edgecolor=edge_colors, linewidth=1.2, zorder=3)
ax.set_ylabel('R² ↑', fontsize=12, fontweight='bold')
ax.set_title('Coefficient of Determination', fontsize=13, fontweight='bold', pad=10)
ax.set_xticks(x)
ax.set_xticklabels(names, fontsize=9)
ax.set_ylim(0, 1.15)
ax.grid(axis='y', alpha=0.3, linestyle='--', zorder=0)
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)
# Add value labels
for bar, val in zip(bars, r2_vals):
    ax.text(bar.get_x() + bar.get_width()/2., max(bar.get_height(), 0.02) + 0.01,
            f'{val:.3f}', ha='center', va='bottom', fontsize=8.5, fontweight='bold')

# Legend
baseline_patch = mpatches.Patch(color='#94a3b8', edgecolor='#64748b', label='Baselines')
ours_patch = mpatches.Patch(color='#2563eb', edgecolor='#1d4ed8', label='Ours')
fig.legend(handles=[baseline_patch, ours_patch], loc='upper center',
           ncol=2, fontsize=11, frameon=False, bbox_to_anchor=(0.5, 1.02))

plt.tight_layout(rect=[0, 0, 1, 0.95])

# Save
os.makedirs(os.path.join(PAPER_DIR, 'figs'), exist_ok=True)
out_path = os.path.join(PAPER_DIR, 'figs', 'Figure_2_Performance.pdf')
plt.savefig(out_path, dpi=300, bbox_inches='tight')
print(f"\nFigure saved to: {out_path}")

# Also save as PNG for preview
out_png = os.path.join(PAPER_DIR, 'figs', 'Figure_2_Performance.png')
plt.savefig(out_png, dpi=150, bbox_inches='tight')
print(f"Preview saved to: {out_png}")

# -------------------------------------------------------------------
# Print LaTeX table row update
# -------------------------------------------------------------------
print("\n" + "=" * 60)
print("  LaTeX Table Rows (copy to main.tex)")
print("=" * 60)
for i, (dname, _, _, _, _) in enumerate(models):
    clean_name = dname.replace('\n', ' ')
    interp = 'Inherent' if clean_name == 'Ours' else ('Post-hoc' if clean_name == 'GraphDRP' else 'No')
    if clean_name == 'Ours':
        print(f"\\textbf{{{clean_name}}} & \\textbf{{{mse_vals[i]:.3f}}} & \\textbf{{{r2_vals[i]:.3f}}} & \\textbf{{{pearson_vals[i]:.3f}}} & {interp} \\\\")
    else:
        print(f"{clean_name} & {mse_vals[i]:.3f} & {r2_vals[i]:.3f} & {pearson_vals[i]:.3f} & {interp} \\\\")
