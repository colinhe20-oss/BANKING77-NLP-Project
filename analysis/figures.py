"""Course figures from integer counts and raw confidence bins. PDF plus 300 dpi PNG."""
from pathlib import Path
import argparse,csv,json,os
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
from matplotlib.lines import Line2D
from matplotlib.ticker import PercentFormatter,MaxNLocator
from matplotlib.patches import Patch

ROOT=Path(__file__).resolve().parents[1]
COL={'G':'#D55E00','P':'#0072B2','B':'#565C65','S':'#0072B2','T':'#D55E00','H':'#009E73'}
INK='#1B2A38'
SUB='#4D6072'
GRID='#DFE5E8'
ORDER='BTHS'
NAMES={'B':'B   原始模型','T':'T   树损失','H':'H   混合损失','S':'S   SFT'}
BETAS={'B':'未训练','S':'β = 1','T':'β = 0','H':'β = 0.25'}

def style():
    faces={f.name for f in fm.fontManager.ttflist}
    family=next((n for n in ['Microsoft YaHei','Noto Sans CJK SC','Noto Sans SC','SimHei','DengXian'] if n in faces),None)
    if not family:raise RuntimeError('Chinese font needed')
    plt.rcParams.update({'font.family':family,'font.size':10,'axes.titlesize':12,'font.weight':'normal',
        'axes.unicode_minus':False,'axes.titleweight':'bold','axes.titlecolor':INK,'axes.labelcolor':SUB,
        'axes.facecolor':'white','figure.facecolor':'white','text.color':INK,'legend.frameon':False,
        'axes.spines.top':False,'axes.spines.right':False,'axes.edgecolor':'#ABB9C3',
        'axes.axisbelow':True,'xtick.color':SUB,'ytick.color':SUB,'xtick.major.size':0,'ytick.major.size':0,
        'pdf.fonttype':42,'ps.fonttype':42,'savefig.dpi':300,'grid.linewidth':.65,'grid.color':GRID})
    return family

def title(fig,text,sub):
    fig.text(.052,.943,text,fontsize=16,fontweight='bold',va='top',ha='left')
    fig.text(.052,.87,sub,fontsize=9.5,color=SUB,va='top',ha='left')

def output(fig,folder,name):
    fig.canvas.draw()
    boxes=[t.get_window_extent(fig.canvas.get_renderer()) for t in fig.findobj(matplotlib.text.Text) if t.get_text() and t.get_visible()]
    frame=fig.bbox
    bad=[b for b in boxes if b.xmin<-3 or b.ymin<-3 or b.xmax>frame.xmax+3 or b.ymax>frame.ymax+3]
    if bad:print(name,'Check text margins',len(bad))
    for ext in ['pdf','png']:
        fig.savefig(folder/(name+'.'+ext),dpi=300,facecolor='white')
    plt.close(fig)
    print('rendered',name,flush=True)

def ablation(stats,folder,source):
    fig,axes=plt.subplots(1,2,figsize=(11.6,5.9))
    fig.subplots_adjust(left=.164,right=.959,bottom=.185,top=.735,wspace=.145)
    title(fig,'训练目标与决策方式的对照',f'{source}    每行 {stats["n"]:,} 题    单轮 LoRA    训练种子 42    G 无效答案按错误计入')
    fig.legend(handles=[Patch(color=COL['G'],label='G  直接生成'),Patch(color=COL['P'],label='P  完整候选打分')],
               loc='upper right',bbox_to_anchor=(.96,.965),ncol=2,columnspacing=1.6,handlelength=1.4)
    for ix,(ax,metric,name) in enumerate(zip(axes,['accuracy','macro_f1'],['准确率（%）','宏平均 F1（%）'])):
        ax.set_title(name,loc='left',pad=11)
        for k,a in enumerate(ORDER):
            y=3-k
            if a=='H':ax.axhspan(y-.465,y+.465,color='#EDF7F3',zorder=0)
            for mode,dy in [('G',.17),('P',-.17)]:
                v=stats['main'][a+'-'+mode][metric]*100
                ax.barh(y+dy,v,height=.245,color=COL[mode])
                ax.text(v+1.2,y+dy,f'{v:.2f}',ha='left',va='center',fontsize=9.2)
            if ix==0:
                ax.text(-.047,y+.125,NAMES[a],va='center',ha='right',weight='bold',transform=ax.get_yaxis_transform(),fontsize=10)
                ax.text(-.047,y-.16,BETAS[a],va='center',ha='right',color=SUB,transform=ax.get_yaxis_transform(),fontsize=8.9)
        ax.set(xlim=(0,112),ylim=(-.5,3.5),yticks=[],xticks=np.arange(0,101,20))
        ax.grid(axis='x')
        ax.spines['bottom'].set_visible(False)
        ax.tick_params(axis='x',pad=7,labelsize=9)
    if 'bootstrap' in stats:
        b=stats['bootstrap']
        note=f"H-P 相对 T-P 的准确率变化为 {100*b['delta']:+.3f} 个百分点，95% 配对区间为 [{100*b['lo']:+.3f}, {100*b['hi']:+.3f}]，相对 S-P 变化为 {100*stats['h_minus_s']:+.3f} 个百分点。"
    else:
        note='验证集只用于核验运行链路。S、T、H 从同一份适配器出发，每组各训练 563 步。'
    fig.text(.052,.053,note,fontsize=9.4,color=SUB)
    output(fig,folder,'ablation')

def decomposition(stats,folder,source):
    fig=plt.figure(figsize=(11.6,5.7))
    title(fig,'从直接生成切换到完整候选打分，哪些答案发生了变化？',f'{source}    同一权重下按问题 ID 配对    每组 {stats["n"]:,} 题    单位为题数')
    ax=fig.add_axes([.139,.20,.438,.462])
    right=fig.add_axes([.611,.20,.357,.462])
    entries=stats['paired']
    blue,green,red='#0072B2','#009E73','#D55E00'
    fig.legend(handles=[Patch(color=red,label='C  正确变错误'),Patch(color=green,label='A  无效变正确'),Patch(color=blue,label='B  合法错答变正确')],
        loc='center left',bbox_to_anchor=(.041,.756),ncol=3,columnspacing=1.55,handlelength=1.3,fontsize=9.3)
    amax=max([entries[a]['A']+entries[a]['B'] for a in ORDER]+[1])
    cmax=max([entries[a]['C'] for a in ORDER]+[1])
    bound=max(amax,cmax)
    ax.set(xlim=(-bound*1.2,bound*1.2),ylim=(-.5,3.5))
    ax.set_yticks(range(4),[NAMES[a] for a in ORDER[::-1]])
    ax.tick_params(axis='y',pad=12,colors=INK)
    ax.tick_params(axis='x',pad=8)
    ax.grid(axis='x')
    ax.xaxis.set_major_locator(MaxNLocator(nbins=7,integer=True,symmetric=True))
    ax.axvline(0,color='#657889',lw=1)
    ax.spines[['left','bottom']].set_visible(False)
    right.set(xlim=(-.5,5.5),ylim=(-.5,3.5))
    right.axis('off')
    for x,h in enumerate(['A','B','C','净变化','R−G','P−R']):
        right.text(x,3.75,h,ha='center',va='center',size=9.3,weight='bold',color=SUB)
    for y,a in enumerate(ORDER[::-1]):
        d=entries[a]
        ax.barh(y,-d['C'],height=.48,color=red)
        ax.barh(y,d['A'],height=.48,color=green)
        ax.barh(y,d['B'],left=d['A'],height=.48,color=blue)
        if y%2==1:right.axhspan(y-.45,y+.45,color='#F3F6F8',lw=0)
        for x,k in enumerate(['A','B','C','net','r_minus_g','p_minus_r']):
            v=d[k]
            txt=str(v) if x<3 or v==0 else f'{v:+d}'
            right.text(x,y,txt,ha='center',va='center',fontsize=10.6,weight='bold' if x==3 else 'normal',color=INK)
    fig.text(.052,.075,'净变化 = A + B − C。R 表示合法贪心，R−G 衡量仅施加合法性约束的净变化，P−R 衡量进一步采用完整路径打分的净变化。',size=9.1,color=SUB)
    output(fig,folder,'decomposition')

def reliability(stats,folder,source,base):
    fig,axes=plt.subplots(2,4,figsize=(12,7.1),sharex=True,sharey=True)
    fig.subplots_adjust(left=.087,right=.977,bottom=.17,top=.751,wspace=.165,hspace=.22)
    title(fig,'置信度与实际正确率',f'{source}    15 个等宽置信度桶    每点为一个非空桶    圆点面积随桶中题数增加    虚线表示理想校准')
    with (base/'bins.csv').open(encoding='utf-8-sig') as f:items=list(csv.DictReader(f))
    for i,mode in enumerate('GP'):
        for j,a in enumerate(ORDER):
            run=a+'-'+mode
            ax=axes[i,j]
            vals=[r for r in items if r['run']==run]
            x=np.array([float(r['confidence']) for r in vals])*100
            y=np.array([float(r['accuracy']) for r in vals])*100
            n=np.array([int(r['n']) for r in vals])
            assert sum(n)==stats['n']
            if i==0:ax.set_title(NAMES[a],pad=10,fontsize=11)
            ax.plot([0,100],[0,100],color='#778491',lw=1,linestyle=(0,(4,3)),zorder=1)
            ax.scatter(x,y,s=13+320*n/stats['n'],c=COL[mode],alpha=.85,edgecolors='white',linewidths=.65,zorder=3)
            ax.grid()
            ax.set(xlim=(-5,105),ylim=(-5,105),xticks=[0,25,50,75,100],yticks=[0,25,50,75,100])
            ax.tick_params(labelsize=8.5,pad=4)
            err=100*stats['main'][run]['ece']
            ax.text(.055,.915,f'{mode}   ECE {err:.2f}%',transform=ax.transAxes,fontsize=9,color=COL[mode],
                    va='top',weight='bold',bbox=dict(facecolor='white',alpha=.82,edgecolor='none',pad=1.5))
            if j==0:ax.set_ylabel('实际正确率（%）',labelpad=8)
    fig.text(.533,.088,'桶内平均置信度（%）',ha='center',size=10,color=SUB)
    fig.text(.052,.035,'G 的置信度取实际生成串的概率，P 取 77 类归一化后的最高概率。两行的概率空间不同，主比较在同一行内进行。',color=SUB,fontsize=9.4)
    output(fig,folder,'reliability')

def training(folder):
    fig,axes=plt.subplots(1,2,figsize=(11.6,5.2))
    fig.subplots_adjust(left=.091,right=.956,bottom=.216,top=.703,wspace=.255)
    title(fig,'三种训练目标下的损失分量', 'BANKING77 训练集    每组 9,003 条    每点汇总连续 20 次更新，末段包含剩余更新')
    handles=[]
    for a,mark,sty in [('T','^','--'),('H','D','-'),('S','o','-.')]:
        rows=[json.loads(s) for s in (ROOT/f'runs/{a}/updates.jsonl').read_bytes().splitlines()]
        chunks=[rows[k:k+20] for k in range(0,len(rows),20)]
        x=[c[-1]['step'] for c in chunks]
        for ax,name in zip(axes,['tree','legal']):
            y=[sum(r['n']*r[name] for r in c)/sum(r['n'] for r in c) for c in chunks]
            line,=ax.plot(x,y,color=COL[a],marker=mark,linestyle=sty,markevery=4,markersize=4.5,linewidth=1.7,label=a+'   '+BETAS[a])
        handles.append(line)
    fig.legend(handles=handles,loc='upper right',bbox_to_anchor=(.97,.962),ncol=3,columnspacing=1.3,fontsize=9.5)
    axes[0].set_title('树分解损失',loc='left',pad=11)
    axes[1].set_title('合法概率惩罚项（未乘 β）',loc='left',pad=11)
    for ax in axes:
        ax.grid(axis='y');ax.tick_params(pad=6,labelsize=9)
        ax.set(xlim=(0,570),xticks=[0,100,200,300,400,500,563],xlabel='优化器更新步数')
        ax.set_ylim(bottom=0)
        ax.set_ylabel('每题平均损失',labelpad=8)
    fig.text(.052,.044,'两项均沿真实后缀求和，再按各步实际样本数加权平均。T 组只记录合法概率惩罚项，该项不参与反向传播。',color=SUB,size=9.3)
    output(fig,folder,'training')

def plot(split):
    family=style()
    base=ROOT/'results'/split
    stats=json.loads((base/'summary.json').read_bytes())
    folder=base/'figures';folder.mkdir(exist_ok=True)
    source='BANKING77 官方测试集' if split=='test' else 'BANKING77 验证集'
    print('font',family)
    ablation(stats,folder,source)
    decomposition(stats,folder,source)
    reliability(stats,folder,source,base)
    if split=='test':training(folder)

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('split',choices=['validation','test'])
    plot(ap.parse_args().split)
