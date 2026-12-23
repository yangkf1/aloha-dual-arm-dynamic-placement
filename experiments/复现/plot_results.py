"""Make the local experimental log from the tables. Requires Chinese fonts."""
import csv,sys,hashlib
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.patches import Rectangle
from matplotlib.lines import Line2D
import matplotlib.font_manager as fm
import numpy as np
out=Path(sys.argv[1]) if len(sys.argv)>1 else Path(__file__).resolve().parents[1]
def read(name):
    with (out/'统计'/name).open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))
# The narrative is specific to this batch. Do not reuse it with different outcomes.
if hashlib.sha256((out/'统计'/'trials.csv').read_bytes()).hexdigest()!='d8926ee9d5a6e180a25e986caafe40fad6f2eb297f17ef95b4edf5bbc95f79bf':
    raise ValueError('This figure contains interpretation specific to the original 70 runs. Use analyze.py for new data.')
tr=read('trials.csv')
S={r['case']:r for r in read('summary.csv')}
def arr(c,k):
    return np.array([float(r[k]) for r in tr if r['case']==c])
def num(c,k):
    return float(S[c]['median_'+k])
def cell(c,k):
    val=S[c]['median_'+k]
    return f'{float(val):.2f}' if val else '—'
assert len(tr)==70 and len(S)==7
available={f.name for f in fm.fontManager.ttflist}
cjk=next(n for n in ['Droid Sans Fallback','Noto Sans CJK SC','Microsoft YaHei','PingFang SC'] if n in available)
plt.rcParams.update({'font.family':['DejaVu Sans',cjk],'pdf.fonttype':42,'axes.unicode_minus':False})
ink='#13283F';soft='#455D70';teal='#006F67';orange='#A64021';blue='#3666A2';line='#D5DEE6'
def text(x,y,s,sz=11,col=ink,bold=False,align='left'):
    return f.text(x,y,s,ha=align,va='center',color=col,fontsize=sz,fontweight='bold' if bold else 'regular')
def rule(y):
    f.add_artist(Line2D([.055,.945],[y,y],lw=.75,color=line,transform=f.transFigure))
def rect(x,y,w,h,c):
    f.add_artist(Rectangle((x,y),w,h,color=c,linewidth=0,transform=f.transFigure,zorder=-1))
def page(i,title,subtitle):
    global f
    f=plt.figure(figsize=(11.7,8.3),facecolor='white')
    text(.055,.946,'AIR 5058     /     ALOHA 双臂动态放置     /     本机实验记录',10,teal,True)
    text(.945,.946,f'2026-12-16       {i} / 2',10,soft,False,'right')
    rule(.917);text(.055,.854,title,22,ink,True);text(.055,.799,subtitle,11.2,soft)
    rule(.077);text(.055,.043,'v4  ·  5e1f9ce      /      Python 3.13.18      /      MuJoCo 4.1.0      /      RTX 4060 Laptop GPU + EGL',9,soft)
    text(.945,.043,'固定种子 620101–620110',9,soft,False,'right')
def finish(name):
    pdf.savefig(f);f.savefig(out/'统计'/name,dpi=175);plt.close(f)
def table(cols,xs,rr,y,dy):
    rect(.055,y-dy*.5,.89,dy,ink)
    for j,(x,s) in enumerate(zip(xs,cols)):text(x,y,s,10,'white',True,'left' if j==0 else 'center')
    for k,row in enumerate(rr):
        yy=y-(k+1)*dy
        if k%2==0:rect(.055,yy-dy*.5,.89,dy,'#EDF3F6')
        for j,(x,s) in enumerate(zip(xs,row)):text(x,yy,s,10.6,teal if j==1 else ink,j==1,'left' if j==0 else 'center')
    rule(yy-dy*.5)
def vals(c,label):
    a=S[c]
    return [label,a['full_pass']+'/10',a['probe_hit_trials'],a['docked']+'/10',cell(c,'step6_to_dock_s'),cell(c,'docked_xy_mm')]
def note(x,y,title,body):
    text(x,y,title,12,ink,True)
    for i,b in enumerate(body):text(x,y-.046-i*.036,b,10.3,soft)
pdf=PdfPages(out/'实验记录.pdf',metadata={'Title':'AIR5058 | v4 本机消融与鲁棒性实验'})
page(1,'完整策略通过 9 轮，关闭紧急退出后通过 7 轮','7 组共 70 轮。每个种子从初始状态独立运行，各对照组在干预前的采样状态与本机基线一致。')
names=[('plan','完整策略  plan'),('no_clear','关闭紧急退出  no_clear'),('wait','直行或等待  wait'),('direct','始终直行  direct'),('mask','遮挡时跟随  mask'),('freeze','遮挡时悬停  freeze'),('push','外力推箱  push')]
table(['实验条件','整轮通过','碰撞轮数','落座通过','穿越耗时 (s)','落座误差 (mm)'],[.071,.36,.48,.60,.736,.879],
      [vals(c,n) for c,n in names],.728,.048)
text(.055,.327,'碰撞按发生探头接触的轮数统计。穿越耗时为进入第 7 步各轮的第 6 步时长中位数，含碰撞轮。',9.8,soft)
text(.055,.294,'误差为通过第 7 步各轮的最终水平误差中位数。未到达或未通过的轮次不计入该指标，横线表示无适用数据。',9.8,soft)
note(.055,.231,'紧急退出单独改变了两轮结果',['仅关闭受阻时的抬升退出，其他候选和评分不变。','620102 和 620109 新增碰撞，620104 两组均碰撞。','10 对样本中 2 对改善、8 对相同，结论限于本批。'])
note(.544,.231,'不同策略的失败原因不同',['直行组全部撞到探头，其中 6 轮仍完成落座。','等待组没有碰撞，但 10 轮均达到 16 秒穿越时限。','归档误差为 1.60 mm，本机为 1.51 mm，分开统计。'])
finish('01_实验总览.png')
page(2,'视觉恢复时，跟随策略在 8 对试验中误差更小','两种遮挡策略均完成 10 次落座。水平误差在恢复观测的第一帧测量，反映短时跟踪效果。')
def plot(x,case1,case2,key,labels,lim,ticks,colors):
    ax=f.add_axes([x,.452,.385,.199]);ix=np.arange(1,11)
    v1,v2=arr(case1,key),arr(case2,key)
    ax.plot([ix-.085,ix+.085],[v1,v2],color='#B9C8D3',lw=1.5)
    for a,b,col,marker in zip((v1,v2),labels,colors,('o','D')):
        ax.scatter(ix+(-.085 if marker=='o' else .085),a,marker=marker,s=34,label=b,color=col,edgecolors='white',lw=.6,zorder=3)
    ax.set(xlim=(.45,10.55),ylim=lim,yticks=ticks,xticks=ix,xticklabels=[f'{i:02}' for i in ix])
    ax.tick_params(labelsize=9,colors=soft,length=0,pad=5)
    ax.set_axisbelow(True);ax.grid(axis='y',color=line,linewidth=.6)
    for sp in ax.spines.values():sp.set_visible(False)
    ax.legend(ncol=2,loc='lower left',bbox_to_anchor=(-.035,1.02),frameon=False,borderaxespad=0,fontsize=9.6,handletextpad=.2,columnspacing=1.1)
    ax.set_xlabel('种子末两位',color=soft,fontsize=9,labelpad=6)
    return ax
text(.055,.735,'恢复观测时的箱架水平误差 (mm)',13,ink,True)
text(.533,.735,'抬箱后零件相对槽位的最大水平偏移 (mm)',13,ink,True)
plot(.090,'mask','freeze','reacquired_xy_mm',['跟随','悬停'],(0,18),[0,4,8,12,16],[teal,orange])
ax=plot(.565,'plan','push','part_max_mm',['无推力','23 N 推力'],(0,26),[0,6,12,18,24],[blue,orange])
ax.axhline(24,ls='--',color=soft,lw=.9);ax.text(10.4,22.7,'24 mm 水平偏移上限',ha='right',va='top',color=soft,fontsize=9)
m=arr('mask','reacquired_xy_mm');z=arr('freeze','reacquired_xy_mm')
note(.055,.337,'0.40 秒遮挡期间，两组均暂停下降',[f'跟随和悬停的中位误差分别为 {np.median(m):.2f} 和 {np.median(z):.2f} mm。',f'逐种子相减，跟随组误差降低的中位数为 {np.median(z-m):.2f} mm。','恢复至松爪均为中位 2.56 秒，整轮均为 9/10。','620104 在遮挡前就已碰撞，不能归因于视觉丢失。'])
note(.533,.337,'第 6 步沿 Y 方向施加 23 N 外力，持续 0.13 秒',[f"最大偏移的中位数由 {num('plan','part_max_mm'):.2f} 增至 {num('push','part_max_mm'):.2f} mm。",'10 轮零件都留在槽内，最大偏移 16.49 mm。','620104 仍在搬运时撞到探头，整轮通过 9/10。','只验证了这一方向、强度和时刻，未测失效边界。'])
text(.055,.108,'判读范围    两图均为按种子配对的仿真数据。恢复时误差更低并未带来更高的最终成功率。',10,teal,True)
finish('02_扰动对照.png')
pdf.close()
