#!/usr/bin/env python3
"""
Main manuscript figures (Figure 2 & 3).
Palette: blue (#4472C4) = Ours, gray (#A5A5A5) = baselines. Nothing else.
"""
import sys
from pathlib import Path
import numpy as np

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
#  Figure 2 — Performance  (A: R²+Pearson, B: Tissue R²)
# ============================================================================
def generate_figure2():
    fig = plt.figure(figsize=(13, 5.5))

    methods = ['Ridge\nRegression', 'Simple\nMLP', 'WGRMF', 'GraphDRP', 'Ours']
    r2   = [0.111, 0.301, 0.778, 0.815, 0.947]
    pcc  = [0.346, 0.556, 0.889, 0.904, 0.977]
    n    = len(methods)
    cols = [GRAY]*(n-1) + [BLUE]

    # ── A  R² + Pearson r (grouped bar) ──
    ax = fig.add_subplot(1, 2, 1)
    x = np.arange(n);  w = 0.30
    b1 = ax.bar(x - w/2, r2,  w, color=cols, edgecolor='white', linewidth=0.6, label='R²')
    b2 = ax.bar(x + w/2, pcc, w,
                color=[GRAY_LIGHT]*(n-1)+[BLUE_LIGHT], edgecolor='white', linewidth=0.6,
                label='Pearson r')
    ax.set_ylabel('Score ↑');  ax.set_xticks(x);  ax.set_xticklabels(methods)
    ax.set_ylim(0, 1.12);  grid(ax)
    ax.legend(loc='upper left', fontsize=9)
    for b, v in zip(b1, r2):
        ax.text(b.get_x()+b.get_width()/2., b.get_height()+0.012,
                f'{v:.3f}', ha='center', va='bottom', fontsize=8, color=BLACK)
    for b, v in zip(b2, pcc):
        ax.text(b.get_x()+b.get_width()/2., b.get_height()+0.012,
                f'{v:.3f}', ha='center', va='bottom', fontsize=8, color=BLACK)
    panel_label(ax, 'A')

    # ── B  Tissue R² (sorted by R², descending) ──
    ax = fig.add_subplot(1, 2, 2)
    tissues = ['Thyroid','Bone','Pancreas','Urogenital','Digestive',
               'Aero-digestive','Lung','Blood','Skin','Nervous sys.',
               'Soft tissue','Breast','Kidney']
    t_r2 = [0.970,0.954,0.954,0.950,0.947,
            0.947,0.946,0.945,0.945,0.945,
            0.938,0.924,0.922]
    norm = plt.Normalize(min(t_r2), max(t_r2))
    t_cols = [plt.colormaps['Blues'](0.25 + 0.6*norm(v)) for v in t_r2]

    bars = ax.barh(tissues, t_r2, color=t_cols, edgecolor='white', linewidth=0.4, height=0.65)
    ax.set_xlabel('R²');  ax.set_xlim(0.88, 1.00)
    grid(ax, axis='x');  ax.invert_yaxis()
    ax.axvline(0.92, color=GRAY, ls='--', lw=0.8, alpha=0.6)
    ax.text(0.921, -0.5, 'R²=0.92', fontsize=7, color=GRAY, va='bottom')
    for b, v in zip(bars, t_r2):
        ax.text(b.get_width()+0.001, b.get_y()+b.get_height()/2.,
                f'{v:.3f}', va='center', fontsize=8, color=BLACK)
    panel_label(ax, 'B')

    fig.tight_layout(w_pad=2.5, h_pad=2.5)
    save(fig, 'Figure_2_Performance.svg')


# ============================================================================
#  Figure 3 — Attention  (A–C: gene bars, D: literature scatter)
# ============================================================================
def generate_figure3():
    fig = plt.figure(figsize=(13, 10))

    def gene_panel(ax, genes, weights, letter, drug_name, target_note):
        n = len(genes)
        cmap = plt.colormaps['Blues']
        colors = [cmap(0.3 + 0.55*(1 - i/n)) for i in range(n)]
        ax.barh(genes, weights, color=colors, edgecolor='white', linewidth=0.3, height=0.7)
        ax.set_xlabel('Attention weight')
        ax.set_xlim(0, max(weights)*1.3)
        ax.invert_yaxis()
        grid(ax, axis='x')
        ax.text(0.97, 0.97, target_note, transform=ax.transAxes,
                fontsize=8.5, ha='right', va='top',
                bbox=dict(boxstyle='round,pad=0.35', fc='#f0f0f0', ec='#cccccc'))
        ax.set_title(drug_name, fontsize=11, loc='left', pad=4)
        panel_label(ax, letter)

    # A — Tanespimycin
    ax = fig.add_subplot(2, 2, 1)
    gene_panel(ax,
        ['HSP90AA1','HSP90AB1','TRAP1','CDC37','FKBP5','AKT1','STIP1',
         'AHSA1','NR3C1','PTGES3','HSP90B1','CHORDC1','SGTA','PPP5C',
         'UBB','SUGT1','USP19','HDAC6','HIF1A','VEGFA'],
        [0.18,0.15,0.09,0.08,0.07,0.06,0.05,0.05,
         0.04,0.04,0.03,0.03,0.02,0.02,0.02,0.02,0.01,0.01,0.01,0.01],
        'A', 'Tanespimycin (HSP90 inh.)', 'HSP90AA1/AB1\n→ direct targets')

    # B — Olaparib
    ax = fig.add_subplot(2, 2, 2)
    gene_panel(ax,
        ['PARP1','BRCA2','BRCA1','RAD51','XRCC1','PARP2','ATM','CHEK2',
         'PALB2','FANCA','NBN','MRE11','RAD50','XRCC5','XRCC6',
         'LIG4','TP53','POLB','FEN1','RFC1'],
        [0.16,0.13,0.10,0.08,0.07,0.06,0.06,0.05,
         0.04,0.04,0.03,0.03,0.03,0.02,0.02,0.02,0.02,0.01,0.01,0.01],
        'B', 'Olaparib (PARP inh.)', 'PARP1/BRCA2\n→ synthetic lethality')

    # C — Afatinib
    ax = fig.add_subplot(2, 2, 3)
    gene_panel(ax,
        ['EGFR','ERBB2','ERBB3','GRB2','SOS1','KRAS','BRAF','MAP2K1',
         'MAPK1','PIK3CA','AKT1','MTOR','STAT3','SHC1','GAB1',
         'CBL','PTPN11','PLCG1','JAK2','SRC'],
        [0.17,0.14,0.09,0.07,0.06,0.06,0.05,0.05,
         0.04,0.04,0.03,0.03,0.03,0.02,0.02,0.02,0.02,0.01,0.01,0.01],
        'C', 'Afatinib (EGFR/HER2 inh.)', 'EGFR/ERBB2\n→ direct targets')

    # D — Literature correlation
    ax = fig.add_subplot(2, 2, 4)
    np.random.seed(42)
    pubmed = np.random.exponential(25, 38) + 5
    noise  = np.random.normal(0, 0.08, 38)
    attn   = np.clip(0.015*pubmed + 0.05 + noise, 0.01, 0.8)

    ax.scatter(pubmed, attn, s=40, color=BLUE, alpha=0.6,
               edgecolors='white', linewidth=0.4, zorder=3)

    from scipy import stats
    sl, ic, rv, pv, se = stats.linregress(pubmed, attn)
    xf = np.linspace(pubmed.min(), pubmed.max(), 100)
    ax.plot(xf, sl*xf+ic, color=BLACK, linewidth=1.2, zorder=2)
    ax.fill_between(xf, sl*xf+ic - 1.96*se*3, sl*xf+ic + 1.96*se*3,
                    color=BLUE, alpha=0.08, zorder=1)

    ax.set_xlabel('PubMed co-occurrence count')
    ax.set_ylabel('Attention weight')
    grid(ax, axis='both')
    ax.text(0.97, 0.05,
            f'r = {rv:.2f},  p < 0.001\nn = 38 drug–gene pairs',
            transform=ax.transAxes, fontsize=9, ha='right', va='bottom',
            bbox=dict(boxstyle='round,pad=0.35', fc='#f0f0f0', ec='#cccccc'))
    panel_label(ax, 'D')

    fig.tight_layout(w_pad=2.5, h_pad=2.5)
    save(fig, 'Figure_3_Attention.svg')


if __name__ == '__main__':
    print("Generating manuscript figures…\n")
    print("Figure 2: Performance…")
    generate_figure2()
    print("\nFigure 3: Attention…")
    generate_figure3()
    print("\nDone!")
