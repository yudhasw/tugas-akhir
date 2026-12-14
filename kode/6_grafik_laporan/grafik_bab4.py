import numpy as np, matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
OUT="laporan/gambar/"  # jalankan dari akar repo
import os; os.makedirs(OUT, exist_ok=True)
plt.rcParams.update({"font.family":"DejaVu Sans","font.size":10,"axes.spines.top":False,"axes.spines.right":False,
                     "axes.edgecolor":"#555","axes.labelcolor":"#263746","xtick.color":"#444","ytick.color":"#444"})
BIRU,ORANYE,TEKS="#2F6FA8","#C27B3F","#263746"
KOMA=FuncFormatter(lambda x,_: (f"{x:g}").replace(".",",").replace("-","−"))
# Angka agregat dari ringkasan_evaluasi.txt (run 9 dan 14 Des 2026; AUROC/AURC dari prediksi gabungan)
uk=["Entropi DET","Entropi TS","Predictive entropy MCD","Mutual information MCD"]
m1=[(0.625,0.579,0.670),(0.656,0.614,0.701),(0.636,0.590,0.682),(0.599,0.551,0.645)]
m2=[(0.691,0.644,0.734),(0.714,0.670,0.757),(0.670,0.625,0.716),(0.680,0.633,0.725)]
fig,ax=plt.subplots(figsize=(7,3.2))
y=np.arange(len(uk))
for d,c,off,lab,mk in [(m1,BIRU,-0.13,"M1","o"),(m2,ORANYE,0.13,"M2","s")]:
    for i,(v,lo,hi) in enumerate(d):
        ax.plot([lo,hi],[i+off,i+off],color=c,lw=2,solid_capstyle="round")
        ax.plot(v,i+off,marker=mk,color=c,ms=8,mec="white",mew=1.5,label=lab if i==0 else None)
        ax.text(hi+0.006,i+off,f"{v:.3f}".replace(".",","),va="center",fontsize=8.5,color=TEKS)
ax.axvline(0.5,color="#888",ls="--",lw=1); ax.text(0.503,3.45,"0,5 = setara acak",fontsize=8.5,color="#555")
ax.set_yticks(y); ax.set_yticklabels(uk); ax.invert_yaxis(); ax.set_ylim(3.6,-0.5)
ax.set_xlim(0.48,0.80); ax.xaxis.set_major_formatter(KOMA)
ax.set_xlabel("AUROC deteksi kesalahan (titik dan CI 95%)"); ax.grid(axis="x",alpha=0.25)
ax.legend(frameon=False,loc="lower left",bbox_to_anchor=(0.0,1.0),ncol=2)
fig.tight_layout(); fig.savefig(OUT+"auroc_galat.png",dpi=300); plt.close(fig)

# Forest plot M2 - M1; arah diseragamkan: positif = M2 lebih baik
rows=[("AUC (TS)",-0.0005,-0.0426,0.0411,+1),
("Balanced accuracy (TS)",0.0216,-0.0220,0.0662,+1),
("ECE (TS)",-0.0127,-0.0299,0.0078,-1),
("Brier score (TS)",-0.0094,-0.0234,0.0058,-1),
("NLL (TS)",-0.0137,-0.0495,0.0242,-1),
("AUROC deteksi kesalahan, entropi DET",0.0660,0.0078,0.1249,+1),
("AURC, entropi DET",-0.0212,-0.0748,0.0273,-1),
("AUROC deteksi kesalahan, entropi TS",0.0576,0.0038,0.1111,+1),
("AURC, entropi TS",-0.0068,-0.0532,0.0377,-1),
("AUROC deteksi kesalahan, PE MCD",0.0333,-0.0266,0.0958,+1),
("AURC, PE MCD",-0.0291,-0.0828,0.0198,-1),
("AUROC deteksi kesalahan, MI MCD",0.0803,0.0216,0.1443,+1),
("AURC, MI MCD",-0.0599,-0.1163,-0.0065,-1),
("BAcc rujuk 20%, entropi TS",0.0146,-0.0384,0.0698,+1),
("BAcc rujuk 20%, PE MCD",0.0199,-0.0344,0.0720,+1),
("BAcc rujuk 20%, MI MCD",0.0560,0.0010,0.1135,+1)]
fig,ax=plt.subplots(figsize=(7.2,5.6))
for i,(n,v,lo,hi,s) in enumerate(rows):
    v,lo,hi=v*s,min(lo*s,hi*s),max(lo*s,hi*s)
    sig=lo>0 or hi<0
    ax.plot([lo,hi],[i,i],color=ORANYE if sig else "#8a96a3",lw=2,solid_capstyle="round")
    ax.plot(v,i,"o",ms=7,color=ORANYE if sig else "white",mec=ORANYE if sig else "#5d6b78",mew=1.5)
ax.axvline(0,color="#555",lw=1)
ax.set_yticks(range(len(rows))); ax.set_yticklabels([r[0] for r in rows],fontsize=9); ax.invert_yaxis()
ax.xaxis.set_major_formatter(KOMA)
ax.set_xlabel("Selisih M2 − M1 (arah diseragamkan: positif = M2 lebih baik)")
for yb in (4.5,12.5): ax.axhline(yb,color="#ddd",lw=0.8)
ax.grid(axis="x",alpha=0.25)
ax.set_title("Titik terisi: CI 95% tidak memuat nol",fontsize=8.5,color="#555",loc="right")
fig.tight_layout(); fig.savefig(OUT+"selisih_m2m1_ringkas.png",dpi=300); plt.close(fig)
print("ok")
