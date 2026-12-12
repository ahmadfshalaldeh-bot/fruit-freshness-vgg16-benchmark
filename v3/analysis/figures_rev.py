import sys, os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import R, AN, FIG, SUPP
"""Revision figures (round 1). No dataset photographs are reproduced."""
import sys, json, numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from design_v2 import t_interval, CLASSES, NAMES
R=R; O=FIG; AN=AN
INK, INK2, GRID = "#0b0b0b", "#52514e", "#d9d8d4"
S1, S2, S3, S4, S5 = "#2a78d6", "#eb6834", "#1baf7a", "#8a5cc9", "#b8860b"
plt.rcParams.update({"font.family":"DejaVu Sans","font.size":9,"axes.edgecolor":INK2,"axes.labelcolor":INK,"xtick.color":INK2,"ytick.color":INK2,
    "axes.titlesize":9.5,"axes.titleweight":"bold","axes.titlelocation":"left","savefig.dpi":600,"legend.frameon":False})
def tidy(ax): ax.spines[["top","right"]].set_visible(False); ax.yaxis.grid(True,color=GRID,lw=0.5); ax.set_axisbelow(True)
A=pd.read_csv(AN+'all_evals.csv')
def acc(run,ev):
    x=A[(A.run==run)&(A['eval']==ev)]; return np.nan if x.empty else float(x.acc.iloc[0])
def mci(v):
    v=np.asarray(v,float); v=v[~np.isnan(v)]; lo,hi=t_interval(v); return v.mean(), v.mean()-lo, hi-v.mean()

# ---- Figure 4: detectors
pr=pd.read_csv(R+'embed/E2b_pr_curves.csv'); det=json.load(open(R+'embed/E2b_detectors.json')); gr=pd.read_csv(R+'embed/E2b_group_recovery.csv')
order=["pHash (D4)","VGG16 (ImageNet)","CLIP ViT-B/32","DINOv2 ViT-S/14","DINOv2 rotation-pooled"]; cols=[INK2,S5,S4,S1,S2]
fig,ax=plt.subplots(1,2,figsize=(7.2,3.6),gridspec_kw={"width_ratios":[1.25,1]})
for d,c in zip(order,cols):
    x=pr[pr.detector==d].sort_values('recall'); ap=None
    ap=det[d]['average_precision']
    ax[0].plot(x.recall,x.precision,color=c,lw=1.4,label=d+(f" (AP {ap:.2f})" if ap else ""))
ax[0].set_xlabel("Recall (sibling pairs found)"); ax[0].set_ylabel("Precision"); ax[0].set_xlim(0,1); ax[0].set_ylim(0,1.02)
ax[0].set_title("a  Sibling detection, all same-class pairs"); ax[0].legend(fontsize=6.4,loc="upper center",bbox_to_anchor=(0.5,-0.2),ncol=2); tidy(ax[0])
g=gr[gr.pair_recall==0.8].set_index('detector').loc[order]; y=np.arange(len(order))
ax[1].barh(y+0.18,100*g.families_in_one_component,0.34,color=S1,label="Families kept whole")
ax[1].barh(y-0.18,100*g.single_family_components,0.34,color=S2,label="Groups holding one family")
ax[1].set_yticks(y,[o.replace(" (ImageNet)","").replace("rotation-pooled","rot.-pooled") for o in order],fontsize=7.4); ax[1].invert_yaxis()
ax[1].set_xlabel("% at 80% pair recall"); ax[1].set_xlim(0,100); ax[1].set_title("b  Rebuilding capture groups"); ax[1].legend(fontsize=6.4,loc="upper center",bbox_to_anchor=(0.4,-0.2),ncol=1)
ax[1].spines[["top","right"]].set_visible(False); ax[1].xaxis.grid(True,color=GRID,lw=0.5); ax[1].set_axisbelow(True)
fig.tight_layout(); fig.savefig(O+"Figure3_detectors.png",facecolor="white"); plt.close(fig)

# ---- Figure 5: residual near-duplicates and audit
P=pd.read_csv(R+'embed/E1b_residual_pairs.csv'); P=P[P.group_a!=P.group_b]
F=pd.read_csv(R+'audit_verdicts/band_pairs_audit.csv',dtype=str); vcol=[c for c in F.columns if c.startswith('verdict')][0]
bands=["0.85-0.88","0.88-0.90","0.90-0.92","0.92-0.94","0.94-0.96","0.96-0.98","0.98-1.00"]
cnt={b:((P.dinov2_sim>=float(b[:4]))&(P.dinov2_sim<(float(b[5:]) if b[5:]!="1.00" else 1.01))).sum() for b in bands}
fig,ax=plt.subplots(1,2,figsize=(7.2,2.9),gridspec_kw={"width_ratios":[1,1.15]})
ax[0].bar(range(7),[cnt[b] for b in bands],color=S1,width=0.7)
for i,b in enumerate(bands): ax[0].text(i,cnt[b],f"{cnt[b]:,}",ha="center",va="bottom",fontsize=6.4,color=INK2)
ax[0].set_xticks(range(7),[b.replace("-","–") for b in bands],rotation=40,ha="right",fontsize=7); ax[0].set_yscale("log"); ax[0].set_ylim(5,2e4)
ax[0].set_ylabel("Cross-group original pairs"); ax[0].set_xlabel("DINOv2 similarity band"); ax[0].set_title("a  Residual near-duplicates"); tidy(ax[0])
cat=[("a","Same photograph",S2),("b","Same fruit, new photo",S5),("a?","Possibly same",S4),("c","Different photo",GRID)]
bot=np.zeros(7)
for code,lab,c in cat:
    v=np.array([(F[F.band==b][vcol]==code).sum() for b in bands])
    ax[1].bar(range(7),v,bottom=bot,color=c,width=0.7,label=lab,edgecolor="white",lw=0.6); bot+=v
ax[1].axvline(3.5,color=INK,lw=0.9,ls="--"); ax[1].text(3.55,21,"cut-off 0.94",fontsize=6.8,color=INK,va="bottom")
ax[1].set_xticks(range(7),[b.replace("-","–") for b in bands],rotation=40,ha="right",fontsize=7); ax[1].set_ylim(0,23)
ax[1].set_ylabel("Audited pairs (20 per band)"); ax[1].set_xlabel("DINOv2 similarity band"); ax[1].set_title("b  Visual audit of 140 pairs")
ax[1].legend(fontsize=6.6,loc="upper left",ncol=1); tidy(ax[1])
fig.tight_layout(); fig.savefig(O+"Figure4_residual.png",facecolor="white"); plt.close(fig)

# ---- Figure 6: dose response + originals-only
D=pd.read_csv(AN+'strict_long.csv.gz'); D=D[D.thr==0.94]
fig=plt.figure(figsize=(7.4,3.5)); gs=fig.add_gridspec(1,3,width_ratios=[1,1,1.15],left=0.1,right=0.99,top=0.9,bottom=0.33,wspace=0.32)
ax=[fig.add_subplot(gs[i]) for i in range(3)]
ks=[0,1,4,7]
for j,(conf,tt) in enumerate([("frozen","a  Frozen VGG16"),("ft","b  Fine-tuned VGG16")]):
    for ev,c,lab in [("orig",S1,"Original capture"),("held",S2,"Withheld versions")]:
        m=[];e=[]
        for k in ks:
            if k in (0,7): v=[acc(f'E3{conf}_s{s}_f{f}_{"clean" if k==0 else "exposed"}',ev) for s in [1,2,3] for f in range(5)]
            else: v=[acc(f'E6{conf}_k{k}_s{s}_f{f}',ev) for s in [1,2,3] for f in range(5)]
            mm,lo,hi=mci(v); m.append(mm); e.append((lo,hi))
        ax[j].errorbar(ks,m,yerr=np.array(e).T,color=c,marker="o",ms=4,lw=1.4,capsize=2,label=lab+", all test images")
        x=D[(D.exp==f'E3{conf}')&(D['eval']==ev)&(~D.linked)]
        sm=[100*x[x.arm==a_].ok.mean() for a_ in ["clean","k1","k4","exposed"]]
        ax[j].plot(ks,sm,color=c,ls="--",lw=1.0,marker="o",ms=3.2,mfc="white",label=lab+", strictly clean images")
    ax[j].set_xticks(ks); ax[j].set_xlim(-0.5,7.5); ax[j].set_xlabel("Exposure level k"); ax[j].set_ylim(97,100.2)
    ax[j].set_title(tt); tidy(ax[j])
ax[0].set_ylabel("Held-out accuracy (%)")
h,l=ax[0].get_legend_handles_labels(); fig.legend(h,l,fontsize=6.4,loc="lower left",bbox_to_anchor=(0.06,0.0),ncol=2)
lab=["Originals\nonly","Donor arm\nk = 0","Exposed arm\nk = 7"]; hs=[]
for i,(conf,c) in enumerate([("frozen",S1),("ft",S3)]):
    for jj,ev in enumerate(["orig","held"]):
        vals=[[acc(f'E8{conf}_origonly_s{s}_f{k}',ev) for s in [1,2] for k in range(5)],
              [acc(f'E3{conf}_s{s}_f{k}_clean',ev) for s in [1,2] for k in range(5)],
              [acc(f'E3{conf}_s{s}_f{k}_exposed',ev) for s in [1,2] for k in range(5)]]
        st=[mci(v) for v in vals]; x=np.arange(3)*1.0+(i*2+jj-1.5)*0.2
        hb=ax[2].bar(x,[s_[0] for s_ in st],0.18,color=c,alpha=1 if ev=="orig" else 0.45,edgecolor="none",
                  yerr=np.array([[s_[1],s_[2]] for s_ in st]).T,capsize=1.2,error_kw=dict(lw=0.6,ecolor=INK2),
                  label=f"{'Frozen' if conf=='frozen' else 'Fine-tuned'}, {'original capture' if ev=='orig' else 'withheld versions'}")
ax[2].set_xticks(range(3),lab,fontsize=7); ax[2].set_ylim(94,100.3); ax[2].set_title("c  Originals-only training"); tidy(ax[2])
h,l=ax[2].get_legend_handles_labels(); fig.legend(h,l,fontsize=6.4,loc="lower right",bbox_to_anchor=(0.995,0.0),ncol=1)
fig.savefig(O+"Figure6_dose.png",facecolor="white"); plt.close(fig)

# ---- Figure 7: gap across architectures, strict, donor redraws
S=pd.read_csv(AN+'strict_summary.csv'); S=S[(S.thr==0.94)]
models=[("E3frozen","VGG16\nfrozen"),("E3ft","VGG16\nfine-tuned"),("E3bR50frozen","ResNet-50\nfrozen"),("E3bR50ft","ResNet-50\nfine-tuned")]
fig,ax=plt.subplots(1,2,figsize=(7.4,2.9),gridspec_kw={"width_ratios":[1.6,1]})
for j,(ev,mk) in enumerate([("orig","o"),("held","s")]):
    for kk,(col,cc,lb) in enumerate([("all",S1,"all test images"),("strict",S2,"strictly clean images")]):
        y=[];lo=[];hi=[]
        for m,_ in models:
            r=S[(S.exp==m)&(S['eval']==ev)].iloc[0]; ci=[float(t) for t in r[f'ci_{col}'].strip('[]').replace(',',' ').split()]
            g=r[f'gap_{col}']; y.append(g); lo.append(g-ci[0]); hi.append(ci[1]-g)
        x=np.arange(4)+(-0.27+0.18*(2*j+kk))
        ax[0].errorbar(x,y,yerr=[lo,hi],fmt=mk,color=cc,ms=4.5,capsize=2,lw=1,mfc=cc if j==0 else "white",
                       label=f"{'Original' if ev=='orig' else 'Withheld'} capture, {lb}")
ax[0].axhline(0,color=INK2,lw=0.8); ax[0].set_xticks(range(4),[m[1] for m in models],fontsize=7.4)
ax[0].set_ylabel("Exposed − unexposed accuracy (pp)"); ax[0].set_title("a  Exposure effect by architecture"); ax[0].legend(fontsize=6.0,loc="upper right"); tidy(ax[0]); ax[0].set_ylim(-0.3,3.6)
for j,(ev,c) in enumerate([("orig",S1),("held",S2)]):
    for r in [0,1,2]:
        if r==0: g=[acc(f'E3frozen_s1_f{k}_exposed',ev)-acc(f'E3frozen_s1_f{k}_clean',ev) for k in range(5)]
        else: g=[acc(f'E7donor{r}_s1_f{k}_exposed',ev)-acc(f'E7donor{r}_s1_f{k}_clean',ev) for k in range(5)]
        m,l,h=mci(g); ax[1].errorbar(r+(-0.12 if j==0 else 0.12),m,yerr=[[l],[h]],fmt="o" if j==0 else "s",color=INK2,mfc=INK2 if j==0 else "white",ms=4.5,capsize=2,lw=1,
                                       label=("Original" if j==0 else "Withheld")+" capture" if r==0 else None)
ax[1].axhline(0,color=INK2,lw=0.8); ax[1].set_xticks([0,1,2],["Submitted\ndonors","Re-draw 1","Re-draw 2"],fontsize=7.4); ax[1].set_xlim(-0.5,2.5)
ax[1].set_title("b  Donor re-draws, frozen VGG16"); ax[1].legend(fontsize=6.4,loc="upper right"); tidy(ax[1]); ax[1].set_ylim(-0.3,3.6)
fig.tight_layout(); fig.savefig(O+"Figure7_architectures.png",facecolor="white"); plt.close(fig)

# ---- Figure 8: corner probes
P8=A.pivot_table(index='run',columns='eval',values='acc').dropna(subset=['orig_corner'])
import re
def fam(r):
    for p,n in [("E3bR50frozen","ResNet-50 frozen"),("E3bR50ft","ResNet-50 fine-tuned"),("E3frozen","VGG16 frozen"),("E6frozen","VGG16 frozen"),("E7donor","VGG16 frozen"),
                ("E3ft","VGG16 fine-tuned"),("E6ft","VGG16 fine-tuned"),("E8frozen","VGG16 frozen, originals only"),("E8ft","VGG16 fine-tuned, originals only")]:
        if r.startswith(p): return n
P8['m']=[fam(r) for r in P8.index]
order8=["VGG16 frozen","VGG16 fine-tuned","ResNet-50 frozen","ResNet-50 fine-tuned","VGG16 frozen, originals only","VGG16 fine-tuned, originals only"]
fig,ax=plt.subplots(figsize=(7.2,2.8))
for j,(a,b,c,lab) in enumerate([("orig_corner","orig",S1,"Black corners added to originals"),("held_filled","held_rot",S2,"Black corners removed from rotations")]):
    for i,m in enumerate(order8):
        x=P8[P8.m==m]; d=(x[a]-x[b]).values; mm,l,h=mci(d)
        ax.errorbar(i+(-0.13 if j==0 else 0.13),mm,yerr=[[l],[h]],fmt="o" if j==0 else "s",color=c,ms=4.5,capsize=2,lw=1,label=lab if i==0 else None)
        ax.text(i,-3.75,f"n={len(x)}",ha="center",fontsize=6.2,color=INK2)
ax.axhline(0,color=INK2,lw=0.8); ax.set_xticks(range(6),[o.replace(", ",",\n").replace(" fine","\nfine").replace(" frozen","\nfrozen") for o in order8],fontsize=6.6)
ax.set_ylabel("Accuracy change (pp)"); ax.set_ylim(-4,1.2); ax.legend(fontsize=6.8,loc="lower left",bbox_to_anchor=(0,0.08)); tidy(ax)
ax.set_title("Corner-artefact probes on the held-out captures")
fig.tight_layout(); fig.savefig(O+"Figure8_corners.png",facecolor="white"); plt.close(fig)

# ---- Figure 9: external test
fig,ax=plt.subplots(1,2,figsize=(7.2,3.3),gridspec_kw={"width_ratios":[1.15,1]})
items=[("E4Xvgg16_image","VGG16\nimage split",S1),("E4Xvgg16_group","VGG16\ngroup split",S1),("E4Xresnet50_image","ResNet-50\nimage split",S4),("E4Xresnet50_group","ResNet-50\ngroup split",S4)]
for i,(t,lab,c) in enumerate(items):
    for j,ev in enumerate(["test","ext"]):
        v=[acc(f'{t}_r{r}',ev) for r in range(3)]; m=np.mean(v)
        ax[0].bar(i+(-0.2 if j==0 else 0.2),m,0.38,color=c,alpha=1 if j==0 else 0.45,edgecolor="white")
        ax[0].scatter([i+(-0.2 if j==0 else 0.2)]*3,v,s=7,color=INK,zorder=3)
        ax[0].text(i+(-0.2 if j==0 else 0.2),max(v)+1.2,f"{m:.1f}",ha="center",fontsize=6.4,color=INK2)
ax[0].set_xticks(range(4),[i[1] for i in items],fontsize=7); ax[0].set_ylim(50,106); ax[0].set_ylabel("Accuracy (%)")
from matplotlib.patches import Patch
ax[0].legend(handles=[Patch(color=INK2),Patch(color=INK2,alpha=0.45)],labels=["Kaggle held-out test","External set (n = 1,193)"],fontsize=6.6,loc="upper center",bbox_to_anchor=(0.5,-0.2),ncol=2)
ax[0].set_title("a  In-dataset vs external accuracy"); tidy(ax[0])
cm=np.zeros((6,6))
for r in range(3):
    p=pd.read_csv(R+f'runs/E4Xvgg16_group_r{r}.ext.csv')
    for a,b in zip(p.label,p.pred): cm[a,b]+=1
cm=100*cm/cm.sum(1,keepdims=True)
im=ax[1].imshow(cm,cmap="Blues",vmin=0,vmax=100)
for a in range(6):
    for b in range(6): ax[1].text(b,a,f"{cm[a,b]:.0f}",ha="center",va="center",fontsize=6.4,color="white" if cm[a,b]>55 else INK)
short=["F apple","R apple","F banana","R banana","F orange","R orange"]
ax[1].set_xticks(range(6),short,rotation=40,ha="right",fontsize=6.6); ax[1].set_yticks(range(6),short,fontsize=6.6)
ax[1].set_xlabel("Predicted"); ax[1].set_ylabel("True (external)"); ax[1].set_title("b  External confusion (%)")
fig.tight_layout(); fig.savefig(O+"Figure9_external.png",facecolor="white"); plt.close(fig)
print("ok")
