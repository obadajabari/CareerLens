"""Generate the two figures for the GitHub README from the recorded scores."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
from pathlib import Path
out = Path(__file__).resolve().parent / "results"
plt.rcParams.update({"font.size":10,"text.color":"#162a3c","axes.spines.top":False,
                     "axes.spines.right":False,"axes.spines.left":False,"axes.spines.bottom":False})
t = pd.read_csv(out / "tuning.csv")
fig, axes = plt.subplots(1,3,figsize=(13,4.5))
titles = ["C / class weight", "Alpha / fit prior", "Depth / min. leaf"]
for ax,(name,g),label in zip(axes,t.groupby("model",sort=False),titles):
    x = np.arange(6)
    labs = [" / ".join(a.split("=")[1] for a in b.split(", ")).replace("balanced","bal.") for b in g.settings]
    ax.set_title(name,loc="left",fontweight="bold",pad=12)
    ax.vlines(x,g.cv_f1,g.train_f1,color="#bac8d6",lw=3)
    ax.scatter(x,g.train_f1,color="#b94c20",label="Training",zorder=4)
    ax.errorbar(x,g.cv_f1,yerr=g.cv_sd,fmt="o",color="#007b76",capsize=4,label="Validation ± 1 SD")
    ax.set_xticks(x,labs,rotation=39,ha="right")
    ax.set_xlabel(label)
    ax.set_ylim(.48,.79)
    ax.grid(axis="y",alpha=.2)
    ax.set_xlim(-.55,5.55)
axes[0].set_ylabel("Macro F1")
fig.legend(*axes[0].get_legend_handles_labels(),loc="upper right",ncol=2,frameon=False)
fig.suptitle("How tuning changes generalization",x=.025,ha="left",fontsize=15,fontweight="bold")
fig.tight_layout(rect=[0,0,1,.94])
fig.savefig(out/"tuning.png",dpi=150)
cm = pd.read_csv(out/"confusion.csv",index_col=0).values
fig,ax=plt.subplots(figsize=(8,5.6))
labels=["AI research","Data eng.","Data science","MLOps","ML"]
pct=cm/cm.sum(axis=1,keepdims=True)
ax.imshow(pct,cmap="BuGn",vmin=0,vmax=1,aspect="auto")
for (i,j),v in np.ndenumerate(cm):
    ax.text(j,i,f"{v:,}\n{pct[i,j]:.1%}",ha="center",va="center",
            color="white" if pct[i,j]>.5 else "#123447")
ax.set_xticks(range(5),labels)
ax.set_yticks(range(5),labels)
ax.set_xlabel("Predicted category",labelpad=10)
ax.set_ylabel("Actual category")
ax.set_title("Logistic regression   /   4,329 test ads",loc="left",pad=16,fontweight="bold",fontsize=15)
fig.tight_layout()
fig.savefig(out/"confusion.png",dpi=150)
