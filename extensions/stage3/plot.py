"""Result figures from verified summary and paired predictions."""
import numpy as np
from report.build_method_figures import setup_style, fig_stage3, plt, BLUE, ORANGE, SUB, INK, OUT, PURPLE
from matplotlib.colors import LinearSegmentedColormap

TEAL = '#007961'
GREY = '#596F87'


def finish(fig,name):
    for ext in ('png','pdf'):
        meta = {'CreationDate':None,'ModDate':None} if ext=='pdf' else {}
        fig.savefig(OUT/f'{name}.{ext}',dpi=300,metadata=meta)
    plt.close(fig)


def axis(ax,title):
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0,labelsize=11,colors=SUB,pad=6)
    ax.set_title(title,fontsize=13,fontweight='bold',loc='left',color=INK,pad=16)
    ax.set_axisbelow(True)


def render(s,groups,changes):
    assert len(s['rows'])==18 and s['test_records']==443520
    setup_style()
    fig_stage3()
    m=s['means']
    fig=plt.figure(figsize=(11,4.5))
    ax=fig.add_axes([.055,.135,.448,.68])
    axis(ax,'A    语义准确率（%）')
    ax.grid(axis='y',color='#E1E8EB')
    ax.set(ylim=(0,91),yticks=range(0,81,20),xticks=[0,1,2],xticklabels=['原表','仅换编号','仅换行序'])
    for a,dx,color in [('T',-.185,GREY),('Remap',.185,TEAL)]:
        vals=[m[a][k][0] for k in ('original','code','row')]
        bars=ax.bar(np.arange(3)+dx,vals,.34,color=color,label=a)
        ax.bar_label(bars,fmt='%.2f',fontsize=10.5,padding=4,color=color,fontweight='bold')
    ax.legend(ncol=2,bbox_to_anchor=(1,1.15),loc='upper right',frameon=False,fontsize=11,
              handlelength=1,columnspacing=1,borderaxespad=0)
    ax=fig.add_axes([.635,.135,.34,.68])
    axis(ax,'B    Remap 相对 T 的增益（百分点）')
    vals=np.array([[next(r['delta_pp'] for r in changes if r['condition']==k+str(i) and r['seed']==seed)
                    for seed in (42,43,44)] for k in ('code','row') for i in (1,2,3)])
    cmap=LinearSegmentedColormap.from_list('gain',['#ECF6F2','#86CFB9',TEAL])
    ax.imshow(vals,aspect='auto',cmap=cmap,vmin=22,vmax=38)
    ax.set_xticks(range(3),['种子 42','种子 43','种子 44'])
    ax.set_yticks(range(6),[f'{k} {i}' for k in ('换号','换序') for i in range(1,4)])
    ax.axhline(2.5,lw=3,color='white')
    for (i,j),v in np.ndenumerate(vals):
        ax.text(j,i,f'{v:+.2f}',color='white' if v>=34 else INK,ha='center',va='center',fontsize=11,fontweight='bold')
    finish(fig,'stage3_results')

    fig=plt.figure(figsize=(11,3.85))
    ax=fig.add_axes([.135,.16,.33,.66])
    axis(ax,'A    定向误判率（%）')
    labels=['Random','T','HN_C','PairRemap','Pair']
    bars=ax.barh(range(5),[m[a]['pair_error'][0] for a in labels],.59,color=[GREY,GREY,GREY,PURPLE,BLUE])
    ax.set(yticks=range(5),yticklabels=labels,xlim=(0,10.6),xticks=range(0,11,2))
    ax.invert_yaxis()
    ax.grid(axis='x',color='#E1E8EB')
    ax.bar_label(bars,fmt='%.2f',padding=4,fontsize=10.5,color=INK)
    ax=fig.add_axes([.615,.16,.355,.66])
    axis(ax,'B    Pair 相对 T 的准确率差（百分点）')
    ax.axvline(0,color=GREY,lw=1)
    ax.grid(axis='x',color='#E1E8EB')
    overall=next(x for x in s['paired'] if x['contrast']=='Pair-T' and x['metric']=='original')
    for i,(r,col) in enumerate(zip([*groups,overall],[BLUE,ORANGE,INK])):
        v=r['delta_pp']
        ax.errorbar(v,2-i,xerr=[[v-r['lo']],[r['hi']-v]],fmt='o',ms=8,lw=2,capsize=5,color=col)
        ax.text(v,2.21-i,f'{v:+.2f}',ha='center',fontsize=11,color=col,fontweight='bold')
    ax.set(yticks=[2,1,0],yticklabels=['目标 33 类','其余 44 类','全部 77 类'],xlim=(-2.5,2.5),ylim=(-.48,2.65))
    finish(fig,'stage3_pair')

    fig=plt.figure(figsize=(11,3.8))
    for i,(k,title,lim) in enumerate([('original','原表准确率',(-2.2,.6)),('code','换号准确率',(-4,41)),
                                     ('row','换序准确率',(-4,36)),('pair_error','定向误判率',(-3.1,1.9))]):
        ax=fig.add_axes([.135+.218*i,.19,.184,.62])
        axis(ax,title+(' ↓' if i==3 else ' ↑'))
        ax.axvline(0,color=GREY,lw=1,ls='--')
        ax.set(xlim=lim,ylim=(-.55,2.7),yticks=[2,1,0],yticklabels=['Pair','Remap','PairRemap'] if not i else [])
        ax.tick_params(axis='x',labelsize=10)
        for j,(arm,col) in enumerate(zip(('Pair','Remap','Joint'),(BLUE,TEAL,PURPLE))):
            r=next(x for x in s['paired'] if x['contrast']==arm+'-T' and x['metric']==k)
            v=r['delta_pp']
            ax.errorbar(v,2-j,xerr=[[v-r['lo']],[r['hi']-v]],fmt='o',ms=7,lw=2,capsize=4,color=col)
            x=np.clip(v,lim[0]+.17*(lim[1]-lim[0]),lim[1]-.17*(lim[1]-lim[0]))
            ax.text(x,2.21-j,f'{v:+.2f}',ha='center',color=col,fontsize=11,fontweight='bold',bbox=dict(fc='white',ec='none',pad=0.6))
    fig.text(.135,.036,'各列均为相对同期 T 的差值（百分点）    |    横线为逐题配对 95% 区间    |    箭头标出更优方向',color=SUB,fontsize=10.5)
    finish(fig,'stage3_joint')
