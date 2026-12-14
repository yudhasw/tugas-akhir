import numpy as np, matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import ndimage
from nilearn import datasets
OUT="laporan/gambar/"  # jalankan dari akar repo
import os; os.makedirs(OUT, exist_ok=True)
plt.rcParams.update({"font.family":"DejaVu Sans","font.size":10,"axes.spines.top":False,"axes.spines.right":False,
                     "axes.edgecolor":"#555","axes.labelcolor":"#222","xtick.color":"#444","ytick.color":"#444"})
BIRU,ORANYE,TEKS="#2F6FA8","#C27B3F","#263746"
from matplotlib.ticker import FuncFormatter
KOMA=FuncFormatter(lambda x,_: (f"{x:g}").replace(".",","))
def koma(ax):
    ax.xaxis.set_major_formatter(KOMA); ax.yaxis.set_major_formatter(KOMA)

# 1. Komposisi kohort per kekuatan medan (angka agregat)
d={"1,5 T":(85,130),"3 T":(60,296)}
fig,ax=plt.subplots(figsize=(6.4,2.2))
for i,(k,(p,s)) in enumerate(d.items()):
    n=p+s
    ax.barh(i,p,color=ORANYE,height=0.55,edgecolor="white",linewidth=2)
    ax.barh(i,s,left=p,color=BIRU,height=0.55,edgecolor="white",linewidth=2)
    ax.text(p/2,i,f"{p} ({p/n:.0%})".replace(".",","),ha="center",va="center",color="white",fontsize=9,fontweight="bold")
    ax.text(p+s/2,i,f"{s} ({s/n:.0%})",ha="center",va="center",color="white",fontsize=9,fontweight="bold")
    ax.text(n+5,i,f"n = {n}",va="center",color=TEKS,fontsize=9)
ax.set_yticks([0,1]); ax.set_yticklabels(list(d)); ax.invert_yaxis()
ax.set_xlabel("Jumlah subjek"); ax.set_xlim(0,400)
from matplotlib.patches import Patch
ax.legend(handles=[Patch(color=ORANYE,label="pMCI"),Patch(color=BIRU,label="sMCI")],frameon=False,loc="lower right",ncol=2,bbox_to_anchor=(1,1.0))
fig.tight_layout(); fig.savefig(OUT+"komposisi_kohort.png",dpi=300); plt.close(fig)

# 2. Contoh augmentasi pada templat publik MNI152 (bukan data ADNI)
t=datasets.load_mni152_template(resolution=1); v=t.get_fdata(); inv=np.linalg.inv(t.affine)
j=int(round((inv@np.array([0,-26,0,1]))[1]))
sl=np.rot90(v[:,j,:]).astype(float)
fg=sl[sl>0]; lo,hi=np.percentile(fg,[0.5,99.5]); s2=np.clip(sl,lo,hi); s2=(s2-fg.mean())/fg.std()
H,W=s2.shape; m=max(H,W)
pad=np.full((m,m),s2.min()); pad[(m-H)//2:(m-H)//2+H,(m-W)//2:(m-W)//2+W]=s2
img=ndimage.zoom(pad,224/m,order=1)
bg=img.min()
def rot(x,a): return ndimage.rotate(x,a,reshape=False,order=1,cval=bg)
def geser(x,f): return ndimage.shift(x,(0,f*224),order=1,cval=bg)
var=[("Asli",img),("Rotasi +5°",rot(img,5)),("Translasi +3%",geser(img,0.03)),("Skala intensitas ×1,1",img*1.1),("Geser intensitas +0,1",img+0.1)]
fig,axs=plt.subplots(1,5,figsize=(10,2.5))
vmin,vmax=img.min(),img.max()*1.1+0.1
for a,(n,x) in zip(axs,var):
    a.imshow(x,cmap="gray",vmin=vmin,vmax=vmax); a.set_title(n,fontsize=9); a.axis("off")
fig.tight_layout(); fig.savefig(OUT+"contoh_augmentasi.png",dpi=300); plt.close(fig)

# 3. Efek temperature scaling dan fungsi entropi (kurva matematis)
p=np.linspace(0.001,0.999,500); l=np.log(p/(1-p))
fig,(a1,a2)=plt.subplots(1,2,figsize=(8.2,3.2))
for T,c,ls in [(1,"#888","-"),(1.5,BIRU,"-"),(3,ORANYE,"-")]:
    a1.plot(p,1/(1+np.exp(-l/T)),color=c,lw=2,ls=ls)
    a1.lines[-1].set_label({1:"T = 1 (sama dengan DET)",1.5:"T = 1,5",3:"T = 3"}[T])
a1.legend(frameon=False,fontsize=8.5,loc="upper left")
a1.set_xlabel("$p_{\\mathrm{DET}}$"); a1.set_ylabel("$p_{\\mathrm{TS}} = \\mathrm{sigmoid}(\\ell/T)$")
a1.set_title("(a) T > 1 melunakkan probabilitas",fontsize=10); a1.set_xlim(0,1); a1.set_ylim(0,1); a1.grid(alpha=0.25)
Hp=-p*np.log(p)-(1-p)*np.log(1-p)
a2.plot(p,Hp,color=BIRU,lw=2); a2.axhline(np.log(2),color="#999",lw=1,ls="--")
a2.text(0.02,np.log(2)+0.015,"maksimum ln 2 ≈ 0,693 pada p = 0,5",fontsize=8.5,color=TEKS)
a2.set_xlabel("Probabilitas pMCI, p"); a2.set_ylabel("Entropi H(p) (nats)")
a2.set_title("(b) Entropi tertinggi saat model paling ragu",fontsize=10); a2.set_xlim(0,1); a2.set_ylim(0,0.78); a2.grid(alpha=0.25)
koma(a1); koma(a2)
fig.tight_layout(); fig.savefig(OUT+"ts_entropi.png",dpi=300); plt.close(fig)
print("ok", j)
