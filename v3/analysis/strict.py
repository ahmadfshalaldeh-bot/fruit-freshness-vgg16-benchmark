import sys, os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import R, AN, FIG, SUPP
import glob, re, numpy as np, pandas as pd
R=R
man=pd.read_csv(R+'audit/manifest_v2.csv'); grp=man.group.to_numpy()
pairs=pd.read_csv(R+'embed/E1b_residual_pairs.csv'); pairs=pairs[pairs.group_a!=pairs.group_b]
def NB(t):
    nb={}
    for a,b in pairs.loc[pairs.dinov2_sim>=t,['group_a','group_b']].itertuples(index=False):
        nb.setdefault(a,set()).add(b); nb.setdefault(b,set()).add(a)
    return nb
NBS={t:NB(t) for t in [0.94,0.96,0.98]}
TR={}
for f in glob.glob(R+'designs/design_s*_f*.csv'):
    s,k=map(int,re.findall(r's(\d)_f(\d)',f)[0]); role=pd.read_csv(f).role.to_numpy()
    TR[(s,k)]=set(grp[np.isin(role,['base','donor_bundle','exposure_bundle'])])
rows=[]
def add(exp,run,s,k,arm):
    for ev in ['orig','held']:
        p=pd.read_csv(R+f'runs/{run}.{ev}.csv'); ok=(p.pred==p.label).astype(int).to_numpy()
        tg=set(p.group)
        for t,nb in NBS.items():
            L=np.array([len(nb.get(g,set()) & (TR[(s,k)]-tg))>0 for g in p.group])
            for g_,o,l in zip(p.group,ok,L): rows.append((exp,s,k,arm,ev,t,g_,o,l))
for tag,seeds in [('E3frozen',[1,2,3]),('E3ft',[1,2,3]),('E3bR50frozen',[1,2]),('E3bR50ft',[1,2])]:
    for s in seeds:
        for k in range(5):
            for arm in ['clean','exposed']: add(tag,f'{tag}_s{s}_f{k}_{arm}',s,k,arm)
for conf in ['frozen','ft']:
    for d in [1,4]:
        for s in [1,2,3]:
            for k in range(5): add(f'E3{conf}',f'E6{conf}_k{d}_s{s}_f{k}',s,k,f'k{d}')
D=pd.DataFrame(rows,columns=['exp','seed','fold','arm','eval','thr','group','ok','linked'])
D.to_parquet('strict_long.parquet') if False else D.to_csv(AN+'strict_long.csv.gz',index=False)
print(len(D))
