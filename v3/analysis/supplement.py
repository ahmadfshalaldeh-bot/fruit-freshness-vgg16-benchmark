"""Supplementary Tables S1-S5 (Excel) and Figure S1."""
import sys, os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import R, SUPP
import numpy as np, pandas as pd, glob
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from sklearn.metrics import precision_recall_fscore_support as prf
fig, axs = plt.subplots(2, 4, figsize=(13, 6))
for col, (tag, nm) in enumerate([('E3frozen', 'VGG16 frozen'), ('E3ft', 'VGG16 fine-tuned'), ('E3bR50frozen', 'ResNet-50 frozen'), ('E3bR50ft', 'ResNet-50 fine-tuned')]):
    for f in sorted(glob.glob(R + f'runs/{tag}_s*_f*_*.history.csv')):
        h = pd.read_csv(f); ep = np.arange(1, len(h) + 1); kw = dict(color="#2a78d6" if 'clean' in f else "#eb6834", lw=0.7, alpha=0.6)
        axs[0, col].plot(ep, h.val_loss, **kw); axs[1, col].plot(ep, 100 * h.val_accuracy, **kw)
    axs[0, col].set_title(nm, fontsize=10); axs[1, col].set_xlabel('Epoch')
    for a in axs[:, col]: a.spines[['top', 'right']].set_visible(False); a.grid(alpha=0.3)
axs[0, 0].set_ylabel('Validation loss'); axs[1, 0].set_ylabel('Validation accuracy (%)')
fig.legend([Line2D([0], [0], color="#2a78d6"), Line2D([0], [0], color="#eb6834")], ['Unexposed arm', 'Exposed arm'], ncol=2, loc='lower center', frameon=False)
fig.tight_layout(rect=(0, 0.04, 1, 1)); fig.savefig(SUPP + 'FigureS1.png', dpi=200)
man = pd.read_csv(R + 'audit/manifest_v2.csv'); comp = []
for f in sorted(glob.glob(R + 'designs/design_s*_f*.csv')):
    d = pd.read_csv(f).merge(man[['relative_path', 'family', 'group']], on='relative_path'); s, k = f.split('design_s')[1].split('.')[0].split('_f')
    r = {'seed': int(s), 'split': int(k)}
    for role in ('base', 'donor_bundle', 'exposure_bundle', 'validation', 'eval_original', 'eval_withheld'):
        q = d[d.role == role]; r[f'{role}_files'] = len(q); r[f'{role}_families'] = q.family.nunique(); r[f'{role}_groups'] = q.group.nunique()
    comp.append(r)
CL = ['Fresh apple', 'Rotten apple', 'Fresh banana', 'Rotten banana', 'Fresh orange', 'Rotten orange']; rows = []
for tag, seeds, nm in [('E3frozen', [1, 2, 3], 'VGG16 frozen'), ('E3ft', [1, 2, 3], 'VGG16 fine-tuned'), ('E3bR50frozen', [1, 2], 'ResNet-50 frozen'), ('E3bR50ft', [1, 2], 'ResNet-50 fine-tuned')]:
    for a, an in [('clean', 'unexposed'), ('exposed', 'exposed')]:
        p = pd.concat([pd.read_csv(R + f'runs/{tag}_s{s}_f{k}_{a}.orig.csv') for s in seeds for k in range(5)])
        P, Rc, F, N = prf(p.label, p.pred, labels=range(6), zero_division=0)
        for c in range(6): rows.append({'model': nm, 'arm': an, 'class': CL[c], 'n': int(N[c]), 'precision_%': round(100 * P[c], 2), 'recall_%': round(100 * Rc[c], 2), 'F1_%': round(100 * F[c], 2)})
with pd.ExcelWriter(SUPP + 'Supplementary_Tables_S1-S5.xlsx') as w:
    pd.read_csv(SUPP + 'TableS1_matched_pairs.csv').to_excel(w, sheet_name='S1_matched_pairs', index=False)
    pd.DataFrame(comp).to_excel(w, sheet_name='S2_split_composition', index=False)
    pd.read_csv(R + 'audit/cross_family_tau0_pairs.csv').to_excel(w, sheet_name='S3_hash_merges', index=False)
    pd.DataFrame(rows).to_excel(w, sheet_name='S4_per_class', index=False)
    for n, f in [('S5a_family_audit', 'families_audit.csv'), ('S5b_top100_pairs', 'top100_pairs_audit.csv'), ('S5c_band_pairs', 'band_pairs_audit.csv')]:
        pd.read_csv(R + 'audit_verdicts/' + f, dtype=str).to_excel(w, sheet_name=n, index=False)
print('supplement written to', SUPP)
