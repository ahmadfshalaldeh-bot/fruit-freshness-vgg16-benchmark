import sys, os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import R, AN, FIG, SUPP
import sys, numpy as np, pandas as pd, json
from design_v2 import paired_cluster_bootstrap
from scipy.stats import binomtest
R=R+'runs/'
rows=[]
for tag,seeds,model in [('E3frozen',[1,2,3],'VGG16 frozen'),('E3ft',[1,2,3],'VGG16 fine-tuned'),('E3bR50frozen',[1,2],'ResNet-50 frozen'),('E3bR50ft',[1,2],'ResNet-50 fine-tuned')]:
  for s in seeds:
    for k in range(5):
      pair=f'{tag}_s{s}_f{k}'; r={'model':model,'pair':pair,'seed':s,'split':k}
      jc=json.load(open(R+pair+'_clean.json')); je=json.load(open(R+pair+'_exposed.json'))
      r.update(n_train=jc['n_train'],updates_clean=jc['updates'],updates_exposed=je['updates'],
               val_clean=round(100*jc['eval']['val']['correct']/jc['eval']['val']['n'],2),val_exposed=round(100*je['eval']['val']['correct']/je['eval']['val']['n'],2))
      for ep in ['orig','held']:
        a=pd.read_csv(R+pair+f'_clean.{ep}.csv').sort_values('row'); b=pd.read_csv(R+pair+f'_exposed.{ep}.csv').sort_values('row')
        ca=(a.pred==a.label).values; cb=(b.pred==b.label).values
        ci=paired_cluster_bootstrap(pd.DataFrame({'cluster':a.group.values,'a':cb.astype(int),'b':ca.astype(int)}))
        n10=int((cb&~ca).sum()); n01=int((ca&~cb).sum())
        r.update({f'{ep}_n':len(a),f'{ep}_unexposed':round(100*ca.mean(),2),f'{ep}_exposed':round(100*cb.mean(),2),f'{ep}_diff':round(100*(cb.mean()-ca.mean()),2),
                  f'{ep}_ci':[round(float(c),2) for c in ci],f'{ep}_exposed_only':n10,f'{ep}_unexposed_only':n01,
                  f'{ep}_mcnemar_p':float(f'{binomtest(n10,n10+n01).pvalue:.3g}') if n10+n01 else 1.0})
      rows.append(r)
D=pd.DataFrame(rows); D.to_csv(SUPP+'TableS1_matched_pairs.csv',index=False); print(D[['pair','orig_diff','orig_ci','held_diff','held_ci']].head(20))
