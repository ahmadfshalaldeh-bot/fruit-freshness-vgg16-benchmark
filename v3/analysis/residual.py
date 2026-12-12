"""E1b residual near-duplicates: counts by similarity band, families and groups involved, extended groups."""
import sys, os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import R
import pandas as pd, numpy as np
from scipy.sparse import coo_matrix; from scipy.sparse.csgraph import connected_components
P = pd.read_csv(R + 'embed/E1b_residual_pairs.csv'); P = P[P.group_a != P.group_b]
print('pairs at or above:', {t: int((P.dinov2_sim >= t).sum()) for t in (0.99, 0.98, 0.96, 0.94, 0.92, 0.90, 0.88, 0.85)})
man = pd.read_csv(R + 'audit/manifest_v2.csv'); g = sorted(man.group.unique()); ix = {x: i for i, x in enumerate(g)}
for t in [0.94, 0.96, 0.98]:
    q = P[P.dinov2_sim >= t]
    A = coo_matrix((np.ones(len(q)), ([ix[a] for a in q.group_a], [ix[b] for b in q.group_b])), shape=(len(g), len(g)))
    print(t, len(q), 'pairs;', len(set(q.family_a) | set(q.family_b)), 'families;', len(set(q.group_a) | set(q.group_b)), 'groups; extended groups', connected_components(A, directed=False)[0])
V = pd.read_csv(R + 'audit_verdicts/band_pairs_audit.csv', dtype=str); vc = [c for c in V.columns if c.startswith('verdict')][0]
print(V.groupby(['band', vc]).size())
