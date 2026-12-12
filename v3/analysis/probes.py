"""E9 corner probes: accuracy change when black corners are added to originals or filled in rotations."""
import sys, os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import AN
import pandas as pd, numpy as np
from scipy.stats import t as tdist
A = pd.read_csv(AN + 'all_evals.csv'); P = A.pivot_table(index='run', columns='eval', values='acc').dropna(subset=['orig_corner'])
def ti(x):
    x = np.asarray(x); m = x.mean(); h = tdist.ppf(0.975, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x)); return f"{m:+.2f} ({m-h:+.2f} to {m+h:+.2f}) n={len(x)}"
def fam(r):
    for p, n in [("E3bR50frozen", "ResNet-50 frozen"), ("E3bR50ft", "ResNet-50 fine-tuned"), ("E3frozen", "VGG16 frozen"), ("E6frozen", "VGG16 frozen"), ("E7donor", "VGG16 frozen"),
                 ("E3ft", "VGG16 fine-tuned"), ("E6ft", "VGG16 fine-tuned"), ("E8frozen", "VGG16 frozen, originals only"), ("E8ft", "VGG16 fine-tuned, originals only")]:
        if r.startswith(p): return n
P['m'] = [fam(r) for r in P.index]
for m, x in P.groupby('m'): print(m, '| corners added', ti(x.orig_corner - x.orig), '| corners filled', ti(x.held_filled - x.held_rot))
for tag, seeds in [('E3frozen', [3]), ('E3ft', [3]), ('E3bR50frozen', [1, 2]), ('E3bR50ft', [1, 2])]:
    g = [P.loc[f'{tag}_s{s}_f{k}_exposed', 'held_filled'] - P.loc[f'{tag}_s{s}_f{k}_clean', 'held_filled'] for s in seeds for k in range(5)]
    print(tag, 'exposure gap on inpainted rotations', ti(g))
