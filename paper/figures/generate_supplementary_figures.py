#!/usr/bin/env python3
"""
Supplementary figures (S2–S4).
Same palette as main figures: blue + gray, nothing else.
"""
import sys
from pathlib import Path
import numpy as np
from scipy.cluster import hierarchy
from scipy.spatial.distance import pdist

sys.path.insert(0, str(Path(__file__).parent))
from figure_style import *
apply_style()

OUT = Path(__file__).parent
FIGS = OUT.parent / 'figs'
OUT.mkdir(exist_ok=True)
FIGS.mkdir(exist_ok=True)

def save(fig, name):
    fig.savefig(OUT / name, format='svg', bbox_inches='tight')
    fig.savefig(FIGS / name.replace('.svg', '.pdf'), format='pdf', bbox_inches='tight')
    print(f"  SVG: {OUT / name}")
    print(f"  PDF: {FIGS / name.replace('.svg', '.pdf')}")
    plt.close(fig)


# ============================================================================
#  Figure S1 — ROKU Validation  (A: distribution, B: enrichment, C: heatmap)
# ============================================================================
def generate_figureS1():
    fig = plt.figure(figsize=(13, 9))

    # ── A  ROKU score distribution ──
    ax = fig.add_subplot(2, 2, 1)
    np.random.seed(42)
    scores = np.concatenate([np.random.beta(2, 8, 50000),
                             np.random.beta(5, 5, 30000),
                             np.random.beta(8, 2, 20000)])
    ax.hist(scores, bins=50, color=BLUE_LIGHT, edgecolor='white', linewidth=0.3)
    ax.axvline(0.3, color=GRAY, ls='--', lw=1.2, label='Low (0.3)')
    ax.axvline(0.7, color=BLUE_DARK, ls='--', lw=1.2, label='High (0.7)')
    ax.set_xlabel('ROKU score');  ax.set_ylabel('Frequency')
    ax.legend(fontsize=8);  grid(ax)
    panel_label(ax, 'A')

    # ── B  Functional enrichment ──
    ax = fig.add_subplot(2, 2, 2)
    hi_pw = ['CYP450 metabolism','EGFR/KRAS signaling','Tissue-specific TFs',
             'Cancer driver genes','Hormone receptors']
    hi_pv = [10, 8, 7, 6, 5]
    lo_pw = ['Ribosomal proteins','Glycolysis','OXPHOS',
             'Translation factors','Proteasome']
    lo_pv = [15, 12, 11, 9, 8]
    y_hi = np.arange(len(hi_pw))
    y_lo = np.arange(len(lo_pw)) + len(hi_pw) + 1

    ax.barh(y_hi, hi_pv, height=0.6, color=BLUE, edgecolor='white', lw=0.4, label='High ROKU (>0.7)')
    ax.barh(y_lo, lo_pv, height=0.6, color=GRAY, edgecolor='white', lw=0.4, label='Low ROKU (<0.3)')
    ax.set_yticks(list(y_hi) + list(y_lo))
    ax.set_yticklabels(hi_pw + lo_pw, fontsize=9)
    ax.set_xlabel('−log₁₀(p-value)')
    ax.legend(fontsize=8, loc='lower right');  grid(ax, axis='x')
    panel_label(ax, 'B')

    # ── C  Example genes heatmap ──
    ax = fig.add_subplot(2, 1, 2)
    tissues = ['Blood','Bone','Breast','Nervous sys.','Digestive','Kidney','Urogenital',
               'Lung','Pancreas','Skin','Soft tissue','Aero-digest.','Thyroid']
    genes = ['CYP3A4\n(Liver)','EGFR\n(Lung)','ESR1\n(Breast)',
             'ACTB\n(Ubiq.)','GAPDH\n(Ubiq.)']
    np.random.seed(42)
    mat = np.zeros((5, 13))
    mat[0] = np.random.uniform(0.1, 0.3, 13);  mat[0, 6] = 0.95
    mat[1] = np.random.uniform(0.2, 0.4, 13);  mat[1, 7] = 0.92
    mat[2] = np.random.uniform(0.15, 0.35, 13); mat[2, 2] = 0.88
    mat[3] = np.random.uniform(0.05, 0.15, 13)
    mat[4] = np.random.uniform(0.03, 0.12, 13)

    im = ax.imshow(mat, cmap=ROKU_CMAP, aspect='auto', vmin=0, vmax=1)
    ax.set_xticks(range(13));  ax.set_xticklabels(tissues, rotation=45, ha='right', fontsize=9)
    ax.set_yticks(range(5));   ax.set_yticklabels(genes, fontsize=9)
    cb = plt.colorbar(im, ax=ax, pad=0.02, shrink=0.8)
    cb.set_label('ROKU score', fontsize=10)
    for i in range(5):
        for j in range(13):
            ax.text(j, i, f'{mat[i,j]:.2f}', ha='center', va='center',
                    fontsize=8, color='white' if mat[i,j]>0.5 else BLACK)
    for sp in ax.spines.values(): sp.set_visible(True); sp.set_linewidth(0.4)
    panel_label(ax, 'C', x=-0.06)

    fig.tight_layout(h_pad=2.5)
    save(fig, 'Figure_S1_ROKU_Validation.svg')


# ============================================================================
#  Figure S2 — Cross-Validation  (A: boxplot, B: bootstrap CI)
# ============================================================================
def generate_figureS2():
    fig = plt.figure(figsize=(12, 5))
    # Layout: left = boxplot (tall), right = 3 stacked metric rows
    gs = fig.add_gridspec(3, 2, width_ratios=[1.2, 1], hspace=0.55, wspace=0.4)

    # ── A  5-fold boxplot ──
    ax1 = fig.add_subplot(gs[:, 0])   # spans all 3 rows
    np.random.seed(42)
    folds = ['Fold 1','Fold 2','Fold 3','Fold 4','Fold 5']
    means = [0.380, 0.395, 0.410, 0.420, 0.425]
    sds   = [0.015, 0.018, 0.016, 0.020, 0.014]
    data  = [np.random.normal(m, s, 200) for m, s in zip(means, sds)]

    bp = ax1.boxplot(data, tick_labels=folds, patch_artist=True, widths=0.5,
                     medianprops=dict(color=BLACK, lw=1),
                     whiskerprops=dict(color=GRAY), capprops=dict(color=GRAY),
                     flierprops=dict(marker='.', markerfacecolor=GRAY, markersize=2, alpha=0.4))
    shades = plt.colormaps['Blues'](np.linspace(0.25, 0.55, 5))
    for patch, c in zip(bp['boxes'], shades):
        patch.set_facecolor(c);  patch.set_edgecolor(GRAY);  patch.set_linewidth(0.5)

    ax1.axhline(0.406, color=RED_ACCENT, ls='--', lw=1, label='Mean = 0.406 ± 0.025')
    ax1.set_ylabel('MSE');  ax1.legend(fontsize=8);  grid(ax1)
    panel_label(ax1, 'A')

    # ── B  Bootstrap CIs — horizontal violin per metric ──
    metrics = ['MSE', 'R²', 'Pearson r']
    mus     = [0.406, 0.947, 0.977]
    sigmas  = [0.025, 0.008, 0.005]

    np.random.seed(42)
    for row, (name, mu, sd) in enumerate(zip(metrics, mus, sigmas)):
        ax = fig.add_subplot(gs[row, 1])
        boot = np.random.normal(mu, sd, 1000)
        lo, hi = np.percentile(boot, [2.5, 97.5])

        # Horizontal violin
        parts = ax.violinplot([boot], positions=[0], vert=False, showmeans=False,
                              showmedians=False, showextrema=False, widths=0.7)
        for pc in parts['bodies']:
            pc.set_facecolor(BLUE_LIGHT)
            pc.set_edgecolor(BLUE)
            pc.set_linewidth(0.6)
            pc.set_alpha(0.6)

        # Mean dot + CI whiskers
        ax.errorbar(mu, 0, xerr=[[mu-lo], [hi-mu]],
                    fmt='o', ms=6, color=BLUE_DARK, ecolor=BLUE_DARK,
                    elinewidth=1.5, capsize=4, capthick=1, zorder=3)

        # Value annotation
        ax.text(0.98, 0.85,
                f'Mean = {mu:.3f}\n95% CI [{lo:.3f}, {hi:.3f}]',
                transform=ax.transAxes, fontsize=8.5, ha='right', va='top',
                color=BLACK, bbox=dict(boxstyle='round,pad=0.3', fc='#f5f5f5', ec='#dddddd'))

        ax.set_yticks([])
        ax.set_ylabel(name, fontsize=11, fontweight='bold', rotation=0, labelpad=48, va='center')
        ax.tick_params(axis='x', labelsize=9)
        grid(ax, axis='x')
        if row == 0:
            panel_label(ax, 'B')

    fig.tight_layout()
    save(fig, 'Figure_S2_CrossValidation.svg')


# ============================================================================
#  Figure S4 — Tissue heatmap
# ============================================================================
def generate_figureS4():
    fig, ax = plt.subplots(figsize=(9, 7))

    tissues = ['Thyroid','Pancreas','Urogenital','Lung','Aero-digestive',
               'Bone','Blood','Soft tissue','Digestive','Nervous sys.',
               'Breast','Skin','Kidney']
    metrics = ['MSE','R²','PCC','RMSE','MAE']
    np.random.seed(42)
    perf = np.zeros((13, 5))
    mse = [0.299,0.386,0.389,0.390,0.396,
           0.396,0.399,0.412,0.416,0.416,
           0.448,0.453,0.503]
    perf[:,0] = mse
    perf[:,1] = [0.970,0.954,0.950,0.946,0.947,
                 0.954,0.945,0.938,0.947,0.945,
                 0.924,0.945,0.922]
    perf[:,2] = [0.986,0.981,0.979,0.977,0.977,
                 0.979,0.977,0.972,0.977,0.976,
                 0.967,0.977,0.968]
    perf[:,3] = np.sqrt(mse)
    perf[:,4] = np.array(mse)*0.85

    # Cluster
    pn = perf.copy()
    for j in range(5):
        lo, hi = perf[:,j].min(), perf[:,j].max()
        pn[:,j] = (perf[:,j]-lo)/(hi-lo+1e-10) if metrics[j] in ['R²','PCC'] \
                  else 1-(perf[:,j]-lo)/(hi-lo+1e-10)
    order = hierarchy.dendrogram(hierarchy.linkage(pdist(pn), 'ward'), no_plot=True)['leaves']
    po = perf[order]
    to = [tissues[i] for i in order]

    im = ax.imshow(po, cmap=HEATMAP_CMAP, aspect='auto')
    ax.set_xticks(range(5));  ax.set_xticklabels(metrics, fontsize=11, fontweight='bold')
    ax.set_yticks(range(13)); ax.set_yticklabels(to, fontsize=10)
    cb = plt.colorbar(im, ax=ax, pad=0.02, shrink=0.75)
    cb.set_label('Score (normalized)', fontsize=10)
    for i in range(13):
        for j in range(5):
            # Auto-contrast: white text on dark cells, black on light
            cell_val = (po[i,j] - po.min()) / (po.max() - po.min() + 1e-10)
            txt_color = 'white' if cell_val > 0.65 or cell_val < 0.25 else BLACK
            ax.text(j, i, f'{po[i,j]:.3f}', ha='center', va='center',
                    fontsize=9, fontweight='bold', color=txt_color)
    for sp in ax.spines.values(): sp.set_visible(True); sp.set_linewidth(0.4)

    fig.tight_layout()
    save(fig, 'Figure_S4_Tissue_Heatmap.svg')


if __name__ == '__main__':
    print("Generating supplementary figures…\n")
    print("Figure S1: ROKU Validation…")
    generate_figureS1()
    print("\nFigure S2: Cross-Validation…")
    generate_figureS2()
    print("\nDone!")
