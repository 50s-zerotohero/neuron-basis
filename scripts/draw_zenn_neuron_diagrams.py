#!/usr/bin/env python3
"""Draw original explanatory diagrams, without loading or running any LLM."""
from pathlib import Path
import os

os.environ.setdefault('MPLCONFIGDIR','/tmp/neuron-basis-mpl')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Circle

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'images/neuron-basis-recall'
FONTS=[Path('/mnt/c/Windows/Fonts/meiryo.ttc'),
       Path('/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc')]
FONT=next((p for p in FONTS if p.exists()),None)
if FONT is None:
    raise RuntimeError('A Japanese font is required; set FONTS to a local font path.')
font_manager.fontManager.addfont(str(FONT))
plt.rcParams.update({'font.family':font_manager.FontProperties(fname=FONT).get_name(),
                     'font.size':14,'svg.fonttype':'path','axes.unicode_minus':False})
INK='#18304a'; MUTED='#53677c'; BLUE='#2573c3'; TEAL='#128477'; ORANGE='#d67c1e'


def label(ax,x,y,text,size=14,color=INK,weight='normal',ha='center',va='center',**kwargs):
    return ax.text(x,y,text,fontsize=size,color=color,weight=weight,ha=ha,va=va,
                   linespacing=1.5,**kwargs)


def box(ax,x,y,w,h,text,face='#f0f5fb',edge='#c9d7e6',size=14,color=INK,weight='normal'):
    ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=0.014,rounding_size=0.12',
                               facecolor=face,edgecolor=edge,linewidth=1.3))
    label(ax,x+w/2,y+h/2,text,size,color,weight)


def arrow(ax,start,end,color=MUTED,lw=2,style='-|>',scale=17,connectionstyle='arc3'):
    ax.add_patch(FancyArrowPatch(start,end,arrowstyle=style,mutation_scale=scale,
                               linewidth=lw,color=color,connectionstyle=connectionstyle))


def save(fig,name):
    OUT.mkdir(parents=True,exist_ok=True)
    for ext in ('png','svg'):
        fig.savefig(OUT/f'{name}.{ext}',dpi=160,facecolor='white',bbox_inches='tight',pad_inches=.2)
    plt.close(fig)


def fixed_output():
    fig,ax=plt.subplots(figsize=(13,8.0));ax.set(xlim=(0,13),ylim=(0,8));ax.axis('off')
    label(ax,6.5,7.65,'同じニューロンは、同じ出力ベクトルを使う',24,weight='bold')
    label(ax,6.5,7.16,'入力で変わるのは、活性 a(x) の大きさと符号',15,color=MUTED)
    columns=[(2.15,'文脈 A',2.0,BLUE,'2w'),(6.5,'文脈 B',.5,TEAL,'0.5w'),
             (10.85,'文脈 C',-1.0,ORANGE,'−w')]
    for x,title,a,color,out in columns:
        box(ax,x-1.86,.9,3.72,5.65,'',face='#fafcfe',edge='#e0e7ef')
        box(ax,x-1.45,5.52,2.9,.68,title,face='#eaf1fb',edge='#bfd2e8',size=17,weight='bold')
        arrow(ax,(x,5.5),(x,5.02))
        box(ax,x-1.45,3.98,2.9,1.0,'同じニューロン\n固定の出力ベクトル w',face='#eef8f5',edge='#9bc6bd',size=14)
        arrow(ax,(x,3.96),(x,3.48))
        label(ax,x,3.17,f'a(x) = {a:g}  →  {out}',17,color=color,weight='bold')
        origin=(x,2.04)
        ax.plot(*origin,'o',color=INK,markersize=4)
        # The gray reference direction w is identical in all three panels.
        ax.plot([x,x+.68],[2.04,2.04+.50],linestyle='--',color='#9caebe',linewidth=1.7)
        label(ax,x+.83,2.65,'w',15,color=MUTED)
        arrow(ax,origin,(x+.68*a,2.04+.50*a),color=color,lw=3.8,scale=23)
        desc='同じ向きに強く足す' if a==2 else ('同じ向きに弱く足す' if a>0 else '反対向きに足す')
        label(ax,x,1.18,desc,14,color=color)
    label(ax,6.5,.45,'固定：w　／　変化：a(x)　／　実際に足すもの：a(x) × w',17,weight='bold')
    label(ax,6.5,.02,'概念図：2次元の矢印は説明用。意味の読み取りや影響は、文脈と後続の計算にも依存する。',11,color=MUTED)
    save(fig,'fixed-output-direction')


def layers():
    fig,ax=plt.subplots(figsize=(12,12.3));ax.set(xlim=(0,12),ylim=(0,12.3));ax.axis('off')
    label(ax,6,11.96,'層を重ね、情報を運び、特徴を更新する',23,weight='bold')
    label(ax,6,11.48,'例：Michael Jordan plays the sport of ___',16,color=MUTED)
    box(ax,2.1,10.52,7.8,.58,'入力トークン → 各位置の内部表現',face='#f3f5f8',size=16)
    arrow(ax,(6,10.5),(6,10.15))
    rows=[(7.65,'ある層','人名などの手がかり'),
          (4.65,'次の層','人名・競技など、関連する手がかり'),
          (1.65,'後ろの層','質問を踏まえた、答えに役立つ表現')]
    for i,(y,title,state) in enumerate(rows):
        box(ax,.6,y,10.8,2.45,'',face='#fafcfe',edge='#d6e0e9')
        label(ax,1.02,y+2.10,title,15,ha='left',weight='bold')
        box(ax,1.02,y+.91,4.48,.87,'Attention\n前までの位置から情報を集める',face='#eaf1fb',edge='#a9c7e9',size=14)
        arrow(ax,(5.58,y+1.34),(6.02,y+1.34),color=INK)
        box(ax,6.12,y+.91,4.85,.87,'MLP\n文脈に応じて特徴を加える・変える',face='#edf8f3',edge='#9ec9b7',size=14)
        arrow(ax,(8.52,y+.87),(8.52,y+.62),color=TEAL,scale=13)
        box(ax,1.02,y+.17,9.95,.46,'残差ストリーム：'+state,face='#fff4df',edge='#ddc596',size=13)
        # A bypass represents the shared state persisting while blocks add updates.
        arrow(ax,(.82,y+1.78),(.82,y+.38),color=ORANGE,lw=2,scale=12)
        if i<2:
            arrow(ax,(6,y-.02),(6,y-.50))
            label(ax,6.5,y-.27,'…' if i==1 else '',16,color=MUTED)
    arrow(ax,(6,1.62),(6,1.22))
    box(ax,2.05,.56,7.9,.62,'最終正規化・LM Head → 次のトークンの確率',face='#f0edf9',edge='#b9add9',size=15)
    label(ax,6,.18,'例：basketball が有力な候補になる',15,weight='bold')
    label(ax,6,-.20,'概念図：特徴名と処理順の例は実測回路ではない。情報は増えるだけでなく、抑制・更新もされる。',10.5,color=MUTED)
    save(fig,'layers-and-features')


if __name__=='__main__':
    fixed_output();layers()
    print('Created two original conceptual diagrams (PNG and SVG); no model calls.')
