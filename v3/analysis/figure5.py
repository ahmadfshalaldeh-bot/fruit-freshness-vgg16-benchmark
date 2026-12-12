import sys, os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import R, AN, FIG, SUPP
import numpy as np, pandas as pd, ast
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
INK2, GRID, S1, S2 = "#52514e", "#d9d8d4", "#2a78d6", "#eb6834"
plt.rcParams.update({"font.family":"DejaVu Sans","font.size":9,"axes.edgecolor":INK2,"xtick.color":INK2,"ytick.color":INK2,"axes.titlesize":9.5,"axes.titleweight":"bold","axes.titlelocation":"left","savefig.dpi":600})
D=pd.read_csv(SUPP+'TableS1_matched_pairs.csv',converters={'orig_ci':ast.literal_eval,'held_ci':ast.literal_eval})
D=D[D.model.str.startswith('VGG')]
fig,axs=plt.subplots(1,2,figsize=(7.6,3.6),sharey=True)
for ax,ep,tt in ((axs[0],'orig','a  Original captures'),(axs[1],'held','b  Withheld derived version')):
    ticks,labels,x0=[],[],0
    for k,(nm,g) in enumerate(D.groupby('model',sort=False)):
        g=g.sort_values(['seed','split']); xs=np.arange(len(g))+x0; x0+=len(g)+1
        lo=g[f'{ep}_diff']-g[f'{ep}_ci'].str[0]; hi=g[f'{ep}_ci'].str[1]-g[f'{ep}_diff']
        ax.errorbar(xs,g[f'{ep}_diff'],yerr=[lo,hi],fmt='o' if k==0 else 's',ms=4,color=S1 if k==0 else S2,ecolor=INK2,elinewidth=0.9,capsize=1.8,label=nm)
        ticks+=list(xs); labels+=[f'S{a}F{b}' for a,b in zip(g.seed,g.split)]
    ax.axhline(0,color=INK2,lw=0.8); ax.set_title(tt); ax.set_xticks(ticks); ax.set_xticklabels(labels,rotation=90,fontsize=5.8)
    ax.spines[['top','right']].set_visible(False); ax.yaxis.grid(True,color=GRID,lw=0.5); ax.set_axisbelow(True)
axs[0].set_ylabel('Exposed − unexposed accuracy (pp)')
h,l=axs[0].get_legend_handles_labels(); fig.legend(h,l,ncol=2,frameon=False,loc='lower center',bbox_to_anchor=(0.5,-0.01),fontsize=7.6)
fig.tight_layout(rect=(0,0.06,1,1)); fig.savefig(FIG+'Figure5_matched.png',facecolor='white')
