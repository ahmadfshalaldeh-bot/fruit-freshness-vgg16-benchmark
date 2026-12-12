import sys, os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import R, AN, FIG, SUPP
import numpy as np, pandas as pd, json
from scipy.stats import t as tdist
A=pd.read_csv(AN+'all_evals.csv')
def acc(run,ev):
    x=A[(A.run==run)&(A['eval']==ev)]; return np.nan if x.empty else float(x.acc.iloc[0])
def tint(x):
    x=np.asarray(x,float); m=x.mean(); h=tdist.ppf(0.975,len(x)-1)*x.std(ddof=1)/np.sqrt(len(x)); return f"{m:+.2f} ({m-h:+.2f} to {m+h:+.2f})"
def fold(f,seeds): return [np.mean([f(s,k) for s in seeds]) for k in range(5)]
print('E6')
for conf in ['frozen','ft']:
  for ev in ['orig','held','val','ext']:
    row=[]
    for kk in [0,1,4,7]:
      run=(lambda s,k: f'E3{conf}_s{s}_f{k}_clean') if kk==0 else (lambda s,k: f'E3{conf}_s{s}_f{k}_exposed') if kk==7 else (lambda s,k,kk=kk: f'E6{conf}_k{kk}_s{s}_f{k}')
      m=np.mean([acc(run(s,k),ev) for s in [1,2,3] for k in range(5)])
      d=tint(fold(lambda s,k: acc(run(s,k),ev)-acc(f'E3{conf}_s{s}_f{k}_clean',ev),[1,2,3])) if kk else ''
      row.append(f'k{kk} {m:.2f} {d}')
    print(conf,ev,' | '.join(row))
print('E7')
for ev in ['orig','held','val']:
  for r in [0,1,2]:
    if r==0: c=lambda k: acc(f'E3frozen_s1_f{k}_clean',ev); e=lambda k: acc(f'E3frozen_s1_f{k}_exposed',ev)
    else: c=lambda k,r=r: acc(f'E7donor{r}_s1_f{k}_clean',ev); e=lambda k,r=r: acc(f'E7donor{r}_s1_f{k}_exposed',ev)
    print(ev,r,f'clean {np.mean([c(k) for k in range(5)]):.2f} exposed {np.mean([e(k) for k in range(5)]):.2f}',tint([e(k)-c(k) for k in range(5)]))
print('E8')
for conf in ['frozen','ft']:
  for ev in ['orig','held','val','ext']:
    o=np.mean([acc(f'E8{conf}_origonly_s{s}_f{k}',ev) for s in [1,2] for k in range(5)])
    c=np.mean([acc(f'E3{conf}_s{s}_f{k}_clean',ev) for s in [1,2] for k in range(5)])
    e=np.mean([acc(f'E3{conf}_s{s}_f{k}_exposed',ev) for s in [1,2] for k in range(5)])
    print(conf,ev,f'origonly {o:.2f} clean {c:.2f} exposed {e:.2f}','o-c',tint(fold(lambda s,k: acc(f'E8{conf}_origonly_s{s}_f{k}',ev)-acc(f'E3{conf}_s{s}_f{k}_clean',ev),[1,2])),
          'e-o',tint(fold(lambda s,k: acc(f'E3{conf}_s{s}_f{k}_exposed',ev)-acc(f'E8{conf}_origonly_s{s}_f{k}',ev),[1,2])))
x=A[A.run.str.startswith('E8')].groupby('run')[['n_train','updates','epochs']].first(); y=A[A.run.str.match(r'E3frozen_s1_f0_clean')][['n_train','updates','epochs']].iloc[0]
print(x.head(3)); print(y.to_dict())
print('E10 external, E3 arms')
for tag,seeds in [('E3frozen',[3]),('E3ft',[3]),('E3bR50frozen',[1,2]),('E3bR50ft',[1,2])]:
  c=[acc(f'{tag}_s{s}_f{k}_clean','ext') for s in seeds for k in range(5)]; e=[acc(f'{tag}_s{s}_f{k}_exposed','ext') for s in seeds for k in range(5)]
  print(tag,f'clean {np.mean(c):.2f} exposed {np.mean(e):.2f} diff', tint(np.subtract(e,c)) if len(c)>1 else '')
print('E4x')
for t in ['E4Xvgg16_image','E4Xvgg16_group','E4Xresnet50_image','E4Xresnet50_group']:
  for ev in ['test','ext']:
    v=[acc(f'{t}_r{r}',ev) for r in range(3)]; print(t,ev,f'{np.mean(v):.2f} ± {np.std(v,ddof=1):.2f}')
print('E9')
P=A.pivot_table(index='run',columns='eval',values='acc')
for pre in ['E3frozen_s3','E3ft_s3','E3bR50frozen','E3bR50ft','E8frozen','E8ft']:
  for arm in ['clean','exposed','']:
    x=P[P.index.str.startswith(pre)&P.index.str.endswith(arm)].dropna(subset=['orig_corner'])
    if arm=='' and not pre.startswith('E8'): continue
    if pre.startswith('E8') and arm: continue
    print(pre,arm,len(x),'orig %.2f corner %.2f | rot %.2f filled %.2f'%(x.orig.mean(),x.orig_corner.mean(),x.held_rot.mean(),x.held_filled.mean()))
