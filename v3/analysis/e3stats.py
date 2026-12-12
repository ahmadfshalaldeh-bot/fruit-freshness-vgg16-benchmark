import sys, os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import R, AN, FIG, SUPP
import numpy as np, pandas as pd, json, sys
from scipy.stats import binomtest, t as tdist
from sklearn.metrics import f1_score
R=R+'runs/'
def ld(run,ev): return pd.read_csv(R+f'{run}.{ev}.csv')
def tint(x):
    x=np.asarray(x); m=x.mean(); h=tdist.ppf(0.975,len(x)-1)*x.std(ddof=1)/np.sqrt(len(x)); return m,m-h,m+h
out={}
for tag,seeds in [('E3frozen',[1,2,3]),('E3ft',[1,2,3]),('E3bR50frozen',[1,2]),('E3bR50ft',[1,2])]:
  for ev in ['orig','held','val']:
    acc={a:{} for a in ['clean','exposed']}; err={'clean':0,'exposed':0}; n=0; disc={}; better=[0,0,0]; f1={'clean':[], 'exposed':[]}
    for s in seeds:
      b=c=0
      for k in range(5):
        P={}
        for a in ['clean','exposed']:
          p=ld(f'{tag}_s{s}_f{k}_{a}',ev).sort_values('row').reset_index(drop=True); P[a]=p
          ok=(p.pred==p.label); acc[a][(s,k)]=100*ok.mean(); err[a]+=int((~ok).sum())
          if ev=='orig': f1[a].append(p)
        n+=len(P['clean'])
        oc=(P['clean'].pred==P['clean'].label).values; oe=(P['exposed'].pred==P['exposed'].label).values
        b+=int((oe&~oc).sum()); c+=int((oc&~oe).sum())
        d=acc['exposed'][(s,k)]-acc['clean'][(s,k)]; better[0 if d>0 else 1 if d==0 else 2]+=1
      disc[s]=(b,c,binomtest(b,b+c,0.5).pvalue if b+c else 1.0)
    cm=np.mean(list(acc['clean'].values())); em=np.mean(list(acc['exposed'].values()))
    split=[np.mean([acc['exposed'][(s,k)]-acc['clean'][(s,k)] for s in seeds]) for k in range(5)]
    m,lo,hi=tint(split)
    r=dict(clean=round(cm,2),exposed=round(em,2),diff=round(em-cm,2),fold_lo=round(lo,2),fold_hi=round(hi,2),n=n,err_clean=err['clean'],err_exposed=err['exposed'],
           better_tied_worse=better,disc={s:(b,c,float(f'{p:.2g}')) for s,(b,c,p) in disc.items()})
    if ev=='val':
      dd=[acc['exposed'][x]-acc['clean'][x] for x in acc['clean']]; r['val_mean']=round(np.mean(dd),2); r['val_sd']=round(np.std(dd,ddof=1),2)
    if ev=='orig':
      for a in ['clean','exposed']:
        allp=pd.concat(f1[a]); r[f'f1_{a}']=round(100*np.mean([f1_score(p.label,p.pred,average='macro') for p in f1[a]]),2)
    out[f'{tag}|{ev}']=r
    print(tag,ev,r)
json.dump(out,open(AN+'e3stats.json','w'),indent=1)
# per class and per version (E3 frozen/ft, all seeds)
CL=['Fresh apple','Rotten apple','Fresh banana','Rotten banana','Fresh orange','Rotten orange']
for tag,seeds in [('E3frozen',[1,2,3]),('E3ft',[1,2,3])]:
  for ev,key in [('orig','label'),('held','variant')]:
    rows=[]
    for s in seeds:
      for k in range(5):
        for a in ['clean','exposed']:
          p=ld(f'{tag}_s{s}_f{k}_{a}',ev); p['arm']=a; p['err']=(p.pred!=p.label).astype(int); rows.append(p)
    D=pd.concat(rows); T=D.pivot_table(index=key,columns='arm',values='err',aggfunc='sum'); T['n']=D[D.arm=='clean'].groupby(key).size()
    print(tag,ev); print(T)
