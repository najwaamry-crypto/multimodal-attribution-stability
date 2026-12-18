"""Technical schematic of RQ1–RQ4. All token arrangements are symbolic, not measured data."""
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, FancyArrowPatch
from itertools import permutations
OUT = Path(__file__).resolve().parent / "figures"
OUT.mkdir(exist_ok=True)
plt.rcParams.update({'font.family':'DejaVu Sans','pdf.fonttype':42,'svg.fonttype':'none','mathtext.fontset':'dejavusans'})
fig,ax=plt.subplots(figsize=(15,9))
fig.subplots_adjust(left=.015,right=.985,bottom=.015,top=.985)
ax.set(xlim=(0,150),ylim=(0,90)); ax.axis('off')
ink='#283437'; blue='#39749A'; gray='#E8ECEC'; mri='#DCE6F1'; pet='#F5E5CC'; clin='#E2EBD8'; yellow='#FFF2CC'
colors={'M':mri,'P':pet,'C':clin,'0':'#FFFFFF'}
def text(x,y,s,fs=10,bold=False,ha='center'):
    ax.text(x,y,s,ha=ha,va='center',fontsize=fs,color=ink,weight='bold' if bold else 'normal',zorder=3)
def box(x,y,w,h,s='',fc=gray,fs=10,bold=False):
    ax.add_patch(Rectangle((x,y),w,h,facecolor=fc,edgecolor=ink,lw=.85,zorder=2))
    if s: text(x+w/2,y+h/2,s,fs,bold)
def wire(points,color=ink,dashed=False,arrow=True):
    ls='--' if dashed else '-'
    for a,b in zip(points[:-2],points[1:-1]): ax.plot([a[0],b[0]],[a[1],b[1]],color=color,lw=1.1,ls=ls,zorder=1)
    a,b=points[-2:]
    if arrow: ax.add_patch(FancyArrowPatch(a,b,arrowstyle='-|>',mutation_scale=10,lw=1.1,color=color,linestyle=ls,shrinkA=0,shrinkB=0,zorder=4))
    else: ax.plot([a[0],b[0]],[a[1],b[1]],color=color,lw=1.1,ls=ls,zorder=1)
def panel(x,y,w,h,title):
    ax.add_patch(Rectangle((x,y),w,h,fill=False,edgecolor='#879092',lw=.9,ls=(0,(4,3))))
    text(x+.6,y+h+1.6,title,12,True,'left')
def tokens(x,y,seq,w=4,h=2.8):
    for j,m in enumerate(seq): box(x+j*w,y,w-.25,h,m,colors[m],9)
def heading(x,y,w,s,fc=gray): box(x,y,w,3.7,s,fc,10,True)
# a: explicit order perturbations, fixed checkpoint and common target for attribution
panel(1,46,72,40,'(a) RQ1 Modality-order sensitivity')
heading(3,80.5,33,'Locked test: n = 164',mri); heading(38,80.5,33,'Exploratory validation: n = 82',clin)
text(19.5,78.7,'E01, E02, E08, E09',9); text(54.5,78.7,'All six configurations',9)
text(14,75.6,'Six input orders',10,True)
for i,p in enumerate(permutations('MPC')):
    y=71.5-i*3.5
    text(4.8,y+1.4,rf'$\pi_{i}$',9); tokens(8,y,p)
    if i==0: text(23,y+2.6,'ref.',9)
    wire([(20,y+1.4),(26,y+1.4)],arrow=False)
wire([(26,55.4),(26,72.9)],arrow=False)
wire([(26,64.2),(30,64.2)])
box(30,59.5,17,9.4,'Fixed\ncheckpoint\n'+r'$f_\theta(z,\pi)$',gray,10)
wire([(47,64.2),(50,64.2)])
box(50,58.5,20,11.4,'Compare with '+r'$\pi_0$'+'\nPrediction TV\nClass agreement\nStrict stability',gray,9)
box(30,47.8,40,7.6,'Signed IG; fixed reference-order class\n'+
    r'$D_{i,s}^{\mathrm{IG}}=\frac{1}{5}\sum_{\pi\ne\pi_0}'
    r'\|\mathbf{a}^{\mathrm{IG}}_{i,s}(\pi)-\mathbf{a}^{\mathrm{IG}}_{i,s}(\pi_0)\|_1$',yellow,10)
wire([(38.5,59.5),(38.5,55.4)])
text(14,49.9,'M: MRI  P: FDG-PET\nC: Clinical',9)
# b: contrast of displacement, not raw attribution
panel(77,46,72,40,'(b) RQ2 Attribution-method dependence')
heading(79,80.5,68,'Exploratory validation (n = 82)',clin)
box(79,68.5,19,8.5,'E01 or E02\nFixed checkpoint\nSame six orders',gray,10)
box(103,73,14,4.7,'IG',mri,11,True); box(103,65,14,4.7,'GI',pet,11,True)
wire([(98,72.75),(100,72.75),(100,75.35),(103,75.35)])
wire([(100,72.75),(100,67.35),(103,67.35)])
for y,q in [(73,'IG'),(65,'GI')]:
    wire([(117,y+2.35),(121,y+2.35)])
    box(121,y-.5,25,5.7,rf'$\mathbf{{a}}^{{\mathrm{{{q}}}}}\in\mathbb{{R}}^3$'+'\n'+r'$a_m=A_m/\sum_r |A_r|$',gray,10)
wire([(133.5,72.5),(133.5,71.5),(147,71.5),(147,62.5),(113,62.5),(113,60.6)])
wire([(133.5,64.5),(133.5,62.5)],arrow=False)
box(91,54.7,44,5.9,r'$D^q_{i,s}=\frac{1}{5}\sum_{\pi\ne\pi_0}\|\mathbf{a}^q_{i,s}(\pi)-\mathbf{a}^q_{i,s}(\pi_0)\|_1$',yellow,12)
wire([(113,54.7),(113,52.7)])
box(79,47.8,68,4.9,r'$D^q_{\mathrm{E02}}-D^q_{\mathrm{E01}}$'+'  |  Paired contrast and bootstrap interval',gray,10)
text(89,64.3,'Fixed target per case\nand checkpoint:\nreference-order class',9)
# c: common ground-truth target, separate reference audit
panel(1,2,72,39,'(c) RQ3 Reproducibility and reference sensitivity')
heading(3,35.6,68,'Exploratory validation (n = 82)',clin)
text(19.5,33.6,'Cross-seed IG reproducibility',10,True); text(54,33.6,'IG reference sensitivity',10,True)
for i,s in enumerate([7,19,123,2026]): box(4+i*8,28.7,7,3.4,str(s),mri,9)
text(19,27.0,'Four independent checkpoints',9)
wire([(19,25.9),(19,24.6)])
box(4,18.2,31,6.4,'Canonical order '+r'$\pi_0$'+'\nGround-truth class as common target',gray,9)
wire([(19.5,18.2),(19.5,16.5)])
box(4,10.1,31,6.4,'Six unordered seed pairs\n492 participant–seed-pair comparisons\nper configuration',gray,9)
wire([(19.5,10.1),(19.5,8.6)])
box(4,4,31,4.6,'Pairwise IG L1 distance\nPrediction agreement rate',yellow,9)
text(54,29.7,'Zero reference',9,True); tokens(48,25.8,'000')
text(54,23.8,'Four training-derived references',9,True)
for i in range(4): tokens(41+i*7.5,20.2,'MPC',w=2.35,h=2.7)
wire([(60,27.2),(71.5,27.2),(71.5,8.75),(70,8.75)])
wire([(54,20.2),(54,19.7)])
box(38,15.2,32,4.5,'Average signed scores,\nthen normalize',gray,9)
wire([(54,15.2),(54,13.5)])
box(38,4,32,9.5,'Compare zero vs. multiple references\nReference-order class held fixed\nPermutation displacement '+r'$D^{IG}$',yellow,9)
# d: intervention and independent control
panel(77,2,72,39,'(d) RQ4 Latent-space perturbation agreement')
heading(79,35.6,68,'Exploratory validation (n = 82) | Fixed reference-order class',clin)
text(88,33.5,'Single ablation',10,True); text(112,33.5,'Progressive deletion',10,True); text(136,33.5,'Majority control',10,True)
for i,p in enumerate(['0PC','M0C','MP0']): tokens(82,28.8-i*3.5,p)
text(88,19.9,r'$|\Delta_m|$ vs. $|A_m^q|$'+'\nIG and GI',9)
wire([(88,17.9),(88,15.6)])
box(79,4,19,11.6,'Top-1 agreement\nNormalized profile L1\nChance-adjusted '+r'$\kappa$',yellow,9)
for i,p in enumerate(['MPC','0PC','00C']):
    tokens(106,28.8-i*3.5,p)
    if i<2: wire([(112,28.8-i*3.5),(112,28.1-i*3.5)])
text(112,19.9,'Steps 1 and 2 shown\nAll six sequences scored',9)
wire([(112,17.9),(112,15.6)])
box(101,4,22,11.6,'Rank IG-selected sequence\nSigned and absolute\nnormalized midranks',yellow,9)
box(126,22,20,9.6,'Most frequent ablation\nleader per model–seed\n(PET for E01 and E02)',gray,9)
wire([(136,22),(136,15.6)])
box(126,4,20,11.6,'Majority-control\ntop-1 agreement\nAttribution-independent\nSame validation cases',yellow,9)
for ext in ['pdf','svg','png']:
    fig.savefig(OUT/f'fig2_experimental_design.{ext}',dpi=600 if ext=='png' else 150,facecolor='white')
plt.close(fig)
