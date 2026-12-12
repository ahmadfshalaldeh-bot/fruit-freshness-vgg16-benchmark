import sys, os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import R, AN, FIG, SUPP
import numpy as np, pandas as pd, sys
from design_v2 import t_interval
D=pd.read_csv(AN+'strict_long.csv.gz')
rng=np.random.default_rng(42)
def boot_gap(x, B=4000):
    # x: rows with arm clean/exposed matched on (seed,fold,group); cluster = group
    w=x.pivot_table(index=['group','seed','fold'],columns='arm',values='ok',aggfunc='mean').dropna()
    d=(w['exposed']-w['clean']).groupby(level='group').agg(['sum','count'])
    s=d['sum'].to_numpy(); c=d['count'].to_numpy(); n=len(s)
    bs=[]
    for _ in range(B):
        i=rng.integers(0,n,n); bs.append(100*s[i].sum()/c[i].sum())
    return 100*s.sum()/c.sum(), np.percentile(bs,[2.5,97.5])
def boot_lr(x,B=4000):
    # clean arm error: linked minus strict, cluster by group
    g=x.groupby(['group','linked']).ok.agg(['sum','count']).reset_index()
    groups=g.group.unique(); idx={k:v for k,v in g.groupby('group')}
    def stat(sel):
        t=pd.concat([idx[k] for k in sel]); a=t[t.linked]; b=t[~t.linked]
        return 100*(1-a['sum'].sum()/a['count'].sum())-100*(1-b['sum'].sum()/b['count'].sum())
    est=stat(groups); bs=[stat(rng.choice(groups,len(groups))) for _ in range(400)]
    return est,np.percentile(bs,[2.5,97.5])
out=[]
for (exp,ev,thr),x in D[D.arm.isin(['clean','exposed'])].groupby(['exp','eval','thr']):
    a,ca=boot_gap(x); s,cs=boot_gap(x[~x.linked])
    cl=x[x.arm=='clean']; nl=int(cl.linked.sum()); 
    el=100*(1-cl[cl.linked].ok.mean()); es=100*(1-cl[~cl.linked].ok.mean())
    r=dict(exp=exp,eval=ev,thr=thr,gap_all=round(a,2),ci_all=np.round(ca,2).tolist(),gap_strict=round(s,2),ci_strict=np.round(cs,2).tolist(),
           n_img=len(cl),n_linked=nl,clean_err_linked=round(el,2),clean_err_strict=round(es,2))
    if thr==0.94 and ev=='orig':
        d,cd=boot_lr(cl); r['err_diff_linked_minus_strict']=round(d,2); r['ci_err_diff']=np.round(cd,2).tolist()
    out.append(r)
O=pd.DataFrame(out); O.to_csv(AN+'strict_summary.csv',index=False)
pd.set_option('display.width',250); pd.set_option('display.max_columns',20)
print(O[O.thr.isin([0.94,0.98])].to_string(index=False))
# dose response strict
print()
for exp in ['E3frozen','E3ft']:
  for ev in ['orig','held']:
    x=D[(D.exp==exp)&(D['eval']==ev)&(D.thr==0.94)]
    line=[]
    for arm in ['clean','k1','k4','exposed']:
        y=x[x.arm==arm]; line.append(f"{arm}: all {100*y.ok.mean():.2f} strict {100*y[~y.linked].ok.mean():.2f}")
    print(exp,ev,' | '.join(line))
