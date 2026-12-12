import sys, os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import R, AN, FIG, SUPP
import json, glob, os, re, numpy as np, pandas as pd, sys
from design_v2 import t_interval
R=R+'runs/'
rows=[]
for f in glob.glob(R+'*.json'):
    if f.endswith('init_weight_hashes.csv'): continue
    j=json.load(open(f))
    for ev,v in j['eval'].items():
        rows.append(dict(run=j['run_id'],eval=ev,n=v['n'],correct=v['correct'],acc=100*v['correct']/v['n'],ft=j['fine_tune'],
                         backbone=j.get('backbone','vgg16'),epochs=j['epochs_run'],updates=j['updates'],n_train=j['n_train']))
A=pd.DataFrame(rows); A.to_csv(AN+'all_evals.csv',index=False)
def acc(run,ev):
    x=A[(A.run==run)&(A['eval']==ev)]
    return np.nan if x.empty else float(x.acc.iloc[0])
def ci(x): x=np.asarray(x,float); x=x[~np.isnan(x)]; return f"{x.mean():.2f} [{t_interval(x)[0]:.2f}, {t_interval(x)[1]:.2f}] (n={len(x)})"
out={}
EVS=['orig','held','orig_corner','held_filled','held_rot','ext']
print('== E3 VGG16 gaps (exposed - clean), pp')
for tag,seeds in [('E3frozen',[1,2,3]),('E3ft',[1,2,3]),('E3bR50frozen',[1,2]),('E3bR50ft',[1,2])]:
    for ev in EVS:
        g=[acc(f'{tag}_s{s}_f{k}_exposed',ev)-acc(f'{tag}_s{s}_f{k}_clean',ev) for s in seeds for k in range(5)]
        c=[acc(f'{tag}_s{s}_f{k}_clean',ev) for s in seeds for k in range(5)]; e=[acc(f'{tag}_s{s}_f{k}_exposed',ev) for s in seeds for k in range(5)]
        if np.all(np.isnan(g)): continue
        print(f'{tag:14s} {ev:12s} clean {np.nanmean(c):.2f} exposed {np.nanmean(e):.2f} gap {ci(g)}')
print('== E6 dose response (frozen/ft), seeds 1-3, mean acc')
for conf in ['frozen','ft']:
    for ev in ['orig','held','ext']:
        line=[]
        for k in [0,1,4,7]:
            if k in (0,7): v=[acc(f'E3{conf}_s{s}_f{f}_{"clean" if k==0 else "exposed"}',ev) for s in [1,2,3] for f in range(5)]
            else: v=[acc(f'E6{conf}_k{k}_s{s}_f{f}',ev) for s in [1,2,3] for f in range(5)]
            line.append(f'k{k}: {np.nanmean(v):.2f} (n={np.sum(~np.isnan(v))})')
        print(conf,ev,' | '.join(line))
    for k in [1,4]:
        for ev in ['orig','held']:
            g=[acc(f'E6{conf}_k{k}_s{s}_f{f}',ev)-acc(f'E3{conf}_s{s}_f{f}_clean',ev) for s in [1,2,3] for f in range(5)]
            print(f'  {conf} k{k}-k0 {ev}: {ci(g)}')
print('== E8 originals only vs E3 clean/exposed (seeds 1,2)')
for conf in ['frozen','ft']:
    for ev in ['orig','held','ext']:
        o=[acc(f'E8{conf}_origonly_s{s}_f{k}',ev) for s in [1,2] for k in range(5)]
        c=[acc(f'E3{conf}_s{s}_f{k}_clean',ev) for s in [1,2] for k in range(5)]
        e=[acc(f'E3{conf}_s{s}_f{k}_exposed',ev) for s in [1,2] for k in range(5)]
        print(f'{conf} {ev}: origonly {np.nanmean(o):.2f} clean {np.nanmean(c):.2f} exposed {np.nanmean(e):.2f}; origonly-clean {ci(np.subtract(o,c))}')
print('== E7 donor redraws (frozen, seed1)')
for ev in ['orig','held']:
    for r in [0,1,2]:
        if r==0: g=[acc(f'E3frozen_s1_f{k}_exposed',ev)-acc(f'E3frozen_s1_f{k}_clean',ev) for k in range(5)]
        else: g=[acc(f'E7donor{r}_s1_f{k}_exposed',ev)-acc(f'E7donor{r}_s1_f{k}_clean',ev) for k in range(5)]
        print(f'{ev} draw{r}: gap {ci(g)}')
print('== E4 / E4x / E5')
for tag in ['E4image','E4photo','E4Xvgg16_image','E4Xvgg16_group','E4Xresnet50_image','E4Xresnet50_group']:
    for ev in ['test','ext']:
        v=[acc(f'{tag}_r{r}',ev) for r in range(3)]
        if not np.all(np.isnan(v)): print(f'{tag:20s} {ev}: {np.round(v,2)} mean {np.nanmean(v):.2f}')
for a in ['image','photo']: print('E5v1',a,acc(f'E5v1_{a}','test'))
