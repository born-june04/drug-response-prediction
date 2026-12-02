import argparse
import os
from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns

ROOT_DIR = Path(__file__).resolve().parents[1]

parser = argparse.ArgumentParser(description="Plot Figure S3: 13-Tissue Raw vs. Tissue-Weighted Comparison")
parser.add_argument(
    '--input-csv',
    type=Path,
    default=ROOT_DIR / 'results/03_weighting_controls_and_13tissue/Figure4B_and_FigureS3_Tissue13_comparison.csv',
    help='Path to 13-tissue comparison CSV',
)
parser.add_argument(
    '--output',
    type=Path,
    default=ROOT_DIR / 'outputs/Figure_S3_Tissue13.png',
    help='Output PNG file path',
)
args = parser.parse_args()

# Set publication style
plt.rcParams['font.family'] = 'DejaVu Sans'
plt.rcParams['font.size'] = 10
plt.rcParams['axes.titlesize'] = 12
plt.rcParams['axes.labelsize'] = 11
plt.rcParams['xtick.labelsize'] = 9
plt.rcParams['ytick.labelsize'] = 9
plt.rcParams['legend.fontsize'] = 10
plt.rcParams['figure.titlesize'] = 14

df = pd.read_csv(args.input_csv)

# Clean tissue names for display
tissue_map = {
    'ALL': 'All Tissues (Total)',
    'aero_digestive_tract': 'Aero-digestive',
    'blood': 'Blood',
    'bone': 'Bone',
    'breast': 'Breast',
    'digestive_system': 'Digestive',
    'kidney': 'Kidney',
    'lung': 'Lung',
    'nervous_system': 'Nervous system',
    'pancreas': 'Pancreas',
    'skin': 'Skin',
    'soft_tissue': 'Soft tissue',
    'thyroid': 'Thyroid',
    'urogenital_system': 'Urogenital'
}
df['display_name'] = df['tissue'].map(tissue_map)

# Separate ALL and individual tissues
df_tissues = df[df['tissue'] != 'ALL'].copy()
# Sort tissues by delta_mse_pct descending
df_tissues = df_tissues.sort_values('delta_mse_pct', ascending=False)
df_sorted = pd.concat([df[df['tissue'] == 'ALL'], df_tissues], ignore_index=True)

# Create 2-panel figure (Panel A: MSE with error bars, Panel B: % Delta MSE change)
fig, axes = plt.subplots(1, 2, figsize=(14, 6.5), gridspec_kw={'width_ratios': [1.3, 1.0]})

# ----------------- Panel A: Grouped Bar Chart of MSE -----------------
ax1 = axes[0]
y_pos = np.arange(len(df_sorted))
height = 0.38

raw_color = '#4A7BB0'       # Soft Steel Blue (Raw Baseline)
wt_color = '#E26D5C'        # Coral Red (Tissue-Weighted)

ax1.barh(y_pos - height/2, df_sorted['raw_mse_mean'], height,
         xerr=df_sorted['raw_mse_sd'], capsize=3, label='Raw (Unweighted)',
         color=raw_color, alpha=0.9, edgecolor='black', linewidth=0.6)
ax1.barh(y_pos + height/2, df_sorted['weighted_mse_mean'], height,
         xerr=df_sorted['weighted_mse_sd'], capsize=3, label='Tissue-Weighted',
         color=wt_color, alpha=0.9, edgecolor='black', linewidth=0.6)

ax1.set_yticks(y_pos)
ax1.set_yticklabels(df_sorted['display_name'])
ax1.invert_yaxis()
ax1.set_xlabel('Test Mean Squared Error (MSE, 3-seed Mean ± SD)')
ax1.set_title('A. 13-Tissue Predictive Error Comparison (MSE)', fontweight='bold', loc='left')
ax1.legend(loc='lower right', frameon=True, framealpha=0.9)
ax1.grid(axis='x', linestyle='--', alpha=0.5)
ax1.set_xlim(0, 1.85)
ax1.axhline(0.5, color='gray', linestyle=':', linewidth=1.2)

# ----------------- Panel B: Relative % Delta MSE -----------------
ax2 = axes[1]
pct_changes = df_sorted['delta_mse_pct'].values
colors = ['#2A9D8F' if x > 0 else '#E76F51' for x in pct_changes]
ax2.barh(y_pos, pct_changes, height=0.6, color=colors, edgecolor='black', linewidth=0.6, alpha=0.85)

ax2.set_yticks(y_pos)
ax2.set_yticklabels([])
ax2.invert_yaxis()
ax2.axvline(0, color='black', linestyle='-', linewidth=0.8)
ax2.axhline(0.5, color='gray', linestyle=':', linewidth=1.2)
ax2.set_xlabel('Relative MSE Change (% ΔMSE: Positive = Improvement)')
ax2.set_title('B. Relative Improvement by Lineage', fontweight='bold', loc='left')
ax2.grid(axis='x', linestyle='--', alpha=0.5)
ax2.set_xlim(-16.5, 6.5)

for i, v in enumerate(pct_changes):
    sign = '+' if v > 0 else ''
    text = f"{sign}{v:.1f}%"
    offset = 0.3 if v >= 0 else -0.3
    ha = 'left' if v >= 0 else 'right'
    ax2.text(v + offset, i, text, va='center', ha=ha, fontsize=8.5, fontweight='semibold')

plt.suptitle('Figure S3: Lineage-Stratified Performance Evaluation (Matched Concatenation-MLP, 3 Seeds)',
             fontsize=13, fontweight='bold', y=0.98)
plt.tight_layout(rect=[0, 0, 1, 0.95])

args.output.parent.mkdir(parents=True, exist_ok=True)
plt.savefig(args.output, dpi=300, bbox_inches='tight')
print(f'Successfully saved Figure S3 to: {args.output}')

