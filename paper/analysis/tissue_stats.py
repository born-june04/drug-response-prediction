"""
Tissue Performance Statistical Analysis
Reads real per-sample predictions from analyze_samples.py output CSV,
computes ANOVA, Tukey HSD, and tissue-stratified metrics.

Usage:
    python paper/analysis/tissue_stats.py [--csv PATH]
"""

import pandas as pd
import numpy as np
from scipy import stats
from statsmodels.stats.multicomp import pairwise_tukeyhsd
import matplotlib.pyplot as plt
import os
import sys
import argparse
import glob

# --- Paths ---
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
RESULTS_DIR  = os.path.join(PROJECT_ROOT, 'paper', 'results')
os.makedirs(RESULTS_DIR, exist_ok=True)

# Tissue label mapping: raw CSV label → paper-friendly name
TISSUE_MAP = {
    'aero_digestive_tract': 'Aero-digestive',
    'blood':                'Blood',
    'bone':                 'Bone',
    'breast':               'Breast',
    'digestive_system':     'Digestive',
    'kidney':               'Kidney',
    'lung':                 'Lung',
    'nervous_system':       'Nervous system',
    'pancreas':             'Pancreas',
    'skin':                 'Skin',
    'soft_tissue':          'Soft tissue',
    'thyroid':              'Thyroid',
    'urogenital_system':    'Urogenital',
}


def find_latest_csv():
    """Find the most recent sample_analysis_*_test.csv."""
    pattern = os.path.join(PROJECT_ROOT, 'sample_analysis_*_test.csv')
    csvs = sorted(glob.glob(pattern), key=os.path.getmtime, reverse=True)
    if not csvs:
        raise FileNotFoundError(f"No sample_analysis CSV found matching {pattern}")
    return csvs[0]


def load_data(csv_path):
    """Load and clean sample-level predictions."""
    df = pd.read_csv(csv_path)
    df['squared_err'] = df['err'] ** 2
    df['tissue_label'] = df['Tissue'].map(TISSUE_MAP).fillna(df['Tissue'])
    print(f"Loaded {len(df)} samples from {os.path.basename(csv_path)}")
    print(f"Tissues: {sorted(df['tissue_label'].unique())}")
    return df


def compute_tissue_metrics(df):
    """Compute MSE, R², Pearson r per tissue."""
    rows = []
    for tissue, g in df.groupby('tissue_label'):
        y_true = g['IC50_true'].values
        y_pred = g['IC50_pred'].values
        n = len(g)
        mse = np.mean(g['squared_err'].values)
        ss_res = np.sum((y_true - y_pred) ** 2)
        ss_tot = np.sum((y_true - np.mean(y_true)) ** 2)
        r2 = 1 - ss_res / ss_tot if ss_tot > 0 else float('nan')
        pearson_r, pearson_p = stats.pearsonr(y_true, y_pred) if n > 2 else (float('nan'), float('nan'))
        rows.append({
            'Tissue': tissue, 'N': n, 'MSE': mse, 'R2': r2,
            'Pearson_r': pearson_r, 'Pearson_p': pearson_p,
            'MAE': np.mean(g['abs_err'].values),
            'RMSE': np.sqrt(mse),
        })
    return pd.DataFrame(rows).sort_values('MSE')


def run_anova(df):
    """One-way ANOVA on per-sample squared error across tissues."""
    groups = [g['squared_err'].values for _, g in df.groupby('tissue_label')]
    f_stat, p_val = stats.f_oneway(*groups)
    return f_stat, p_val, len(groups)


def run_tukey(df):
    """Post-hoc Tukey HSD on squared error."""
    result = pairwise_tukeyhsd(df['squared_err'], df['tissue_label'], alpha=0.05)
    return result


def generate_report(df, tissue_df, f_stat, p_val, k, tukey_result):
    """Generate text report."""
    n_sig = sum(tukey_result.reject)
    report = []
    report.append("=" * 60)
    report.append("  Tissue Performance Statistical Report")
    report.append("=" * 60)
    report.append(f"\nSamples: {len(df)}")
    report.append(f"Tissue types: {k}")
    report.append(f"\n--- ANOVA (one-way, squared error) ---")
    report.append(f"F = {f_stat:.2f}, p = {p_val:.2e}, n = {len(df)}")
    report.append(f"\n--- Post-hoc Tukey HSD ---")
    report.append(f"Significant pairwise differences: {n_sig}")
    report.append(f"\n--- Per-Tissue Metrics ---")
    report.append(tissue_df.to_string(index=False, float_format='%.4f'))
    report.append(f"\n--- Overall ---")
    overall_mse = np.mean(df['squared_err'])
    y_true = df['IC50_true'].values
    y_pred = df['IC50_pred'].values
    overall_r2 = 1 - np.sum((y_true - y_pred) ** 2) / np.sum((y_true - np.mean(y_true)) ** 2)
    overall_r, _ = stats.pearsonr(y_true, y_pred)
    report.append(f"MSE = {overall_mse:.4f}, R² = {overall_r2:.4f}, Pearson r = {overall_r:.4f}")
    report.append("")
    text = "\n".join(report)
    return text


def create_plot(tissue_df, output_path):
    """Create tissue performance bar chart."""
    fig, axes = plt.subplots(1, 3, figsize=(16, 6))

    tissues = tissue_df['Tissue'].values
    y_pos = np.arange(len(tissues))

    # Panel 1: MSE
    ax = axes[0]
    ax.barh(y_pos, tissue_df['MSE'], color='#4472C4', edgecolor='white', height=0.6)
    ax.set_yticks(y_pos); ax.set_yticklabels(tissues)
    ax.set_xlabel('MSE'); ax.set_title('Mean Squared Error')
    ax.invert_yaxis()
    for i, v in enumerate(tissue_df['MSE']):
        ax.text(v + 0.005, i, f'{v:.3f}', va='center', fontsize=8)

    # Panel 2: R²
    ax = axes[1]
    ax.barh(y_pos, tissue_df['R2'], color='#4472C4', edgecolor='white', height=0.6)
    ax.set_yticks(y_pos); ax.set_yticklabels([])
    ax.set_xlabel('R²'); ax.set_title('Coefficient of Determination')
    ax.set_xlim(0.85, 1.0)
    ax.invert_yaxis()
    for i, v in enumerate(tissue_df['R2']):
        ax.text(v + 0.001, i, f'{v:.3f}', va='center', fontsize=8)

    # Panel 3: Pearson r
    ax = axes[2]
    ax.barh(y_pos, tissue_df['Pearson_r'], color='#4472C4', edgecolor='white', height=0.6)
    ax.set_yticks(y_pos); ax.set_yticklabels([])
    ax.set_xlabel('Pearson r'); ax.set_title('Pearson Correlation')
    ax.set_xlim(0.92, 1.0)
    ax.invert_yaxis()
    for i, v in enumerate(tissue_df['Pearson_r']):
        ax.text(v + 0.001, i, f'{v:.3f}', va='center', fontsize=8)

    fig.suptitle('Tissue-Stratified Predictive Performance', fontsize=14, fontweight='bold')
    fig.tight_layout()
    fig.savefig(output_path, dpi=150, bbox_inches='tight')
    print(f"Plot saved: {output_path}")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--csv', default=None, help='Path to sample_analysis CSV')
    args = parser.parse_args()

    csv_path = args.csv or find_latest_csv()
    df = load_data(csv_path)

    # Compute metrics
    tissue_df = compute_tissue_metrics(df)
    print("\n" + tissue_df.to_string(index=False, float_format='%.4f'))

    # ANOVA
    f_stat, p_val, k = run_anova(df)
    print(f"\nANOVA: F = {f_stat:.2f}, p = {p_val:.2e}")

    # Tukey HSD
    tukey = run_tukey(df)
    n_sig = sum(tukey.reject)
    print(f"Tukey HSD: {n_sig} significant pairwise differences")

    # Report
    report = generate_report(df, tissue_df, f_stat, p_val, k, tukey)
    report_path = os.path.join(RESULTS_DIR, 'tissue_statistical_report.txt')
    with open(report_path, 'w') as f:
        f.write(report)
    print(f"\nReport saved: {report_path}")

    # Plot
    plot_path = os.path.join(RESULTS_DIR, 'tissue_performance_stats.png')
    create_plot(tissue_df, plot_path)

    # CSV export for other scripts
    csv_out = os.path.join(RESULTS_DIR, 'tissue_metrics.csv')
    tissue_df.to_csv(csv_out, index=False)
    print(f"Metrics CSV: {csv_out}")


if __name__ == '__main__':
    main()
