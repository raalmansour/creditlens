"""Generate accessible, publication-ready plots from reproducible reports."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

COLORS={"Majority baseline":"#8594A2","Logistic regression":"#386FA4","XGBoost":"#087F69"}
NAVY="#142F3D"; GREEN="#087F69"; AMBER="#C46B37"; GRAY="#65798A"
def style():
    plt.rcParams.update({"font.family":"DejaVu Sans","font.size":10,"axes.spines.top":False,
        "axes.spines.right":False,"axes.titleweight":"bold","axes.labelcolor":NAVY,"text.color":NAVY,
        "axes.edgecolor":"#C7D3D9","grid.color":"#DFE7EA","figure.facecolor":"white","axes.facecolor":"white"})
def finish(fig,out,name):
    fig.savefig(out/name,dpi=160,bbox_inches="tight",facecolor="white")
    plt.close(fig)
def create_figures(root):
    style(); p=Path(root)/"reports";out=p/"figures";out.mkdir(exist_ok=True)
    summary=json.loads((p/"summary.json").read_text())
    metrics=pd.read_csv(p/"model_metrics.csv").query("split == 'test'")
    cls=pd.read_csv(p/"class_distribution.csv").query("stage == 'deduplicated'").sort_values("actual_label")
    mis=pd.read_csv(p/"missingness.csv").head(8)
    fig,axs=plt.subplots(1,2,figsize=(12,4.2),gridspec_kw={"width_ratios":[1,1.75]},layout="constrained")
    ax=axs[0]; bars=ax.bar(["Not bankrupt","Bankrupt"],cls.records,color=[GREEN,AMBER],width=.6);ax.bar_label(bars,labels=[f"{n:,}" for n in cls.records],padding=3,fontweight="bold");ax.set_ylim(0,cls.records.max()*1.18);ax.set_title("Class imbalance after deduplication",loc="left");ax.set_ylabel("Financial records");ax.grid(axis="y",alpha=.6);ax.set_axisbelow(True)
    ax=axs[1]; z=mis.iloc[::-1];ax.barh(z.source_column,z.missing_pct,color=GRAY);ax.set_title("Highest missing-value rates (raw data)",loc="left");ax.set_xlabel("Missing cells (%)")
    for y,v in enumerate(z.missing_pct): ax.text(v+.5,y,f"{v:.1f}%",va="center",fontsize=9)
    ax.set_xlim(0,max(z.missing_pct)*1.17);fig.suptitle("Data quality | CreditLens",fontsize=16,fontweight="bold",x=.02,ha="left")
    finish(fig,out,"01_data_quality.png")
    pr=pd.read_csv(p/"pr_curve.csv"); roc=pd.read_csv(p/"roc_curve.csv")
    fig,axs=plt.subplots(1,2,figsize=(12,4.5),layout="constrained")
    for m,g in pr.groupby("model"):
        ap=metrics.loc[metrics.model.eq(m),"average_precision"].iloc[0]
        axs[0].step(g.recall,g.precision,where="post",label=f"{m}  AP {ap:.3f}",color=COLORS[m],lw=2)
    for m,g in roc.groupby("model"):
        auc=metrics.loc[metrics.model.eq(m),"roc_auc"].iloc[0]
        axs[1].plot(g.fpr,g.tpr,label=f"{m}  AUC {auc:.3f}",color=COLORS[m],lw=2)
    axs[1].plot([0,1],[0,1],ls=":",lw=1,color=GRAY)
    for ax in axs: ax.grid(alpha=.5);ax.legend(loc="lower right" if ax is axs[1] else "upper right",frameon=False,fontsize=8);ax.set_xlim(0,1);ax.set_ylim(0,1.02)
    axs[0].set(title="Precision–recall curves",xlabel="Recall",ylabel="Precision")
    axs[1].set(title="ROC curves",xlabel="False positive rate",ylabel="True positive rate")
    fig.suptitle("Held-out test discrimination",fontsize=16,fontweight="bold",x=.02,ha="left")
    finish(fig,out,"02_discrimination.png")
    fig,axs=plt.subplots(1,2,figsize=(11,4.4),layout="constrained")
    for ax,(_,row) in zip(axs,metrics[metrics.model.ne("Majority baseline")].iterrows()):
        matrix=np.array([[row.tn,row.fp],[row.fn,row.tp]])
        ax.imshow(matrix,cmap="Blues",vmin=0,vmax=matrix.max())
        for i in range(2):
            for j in range(2): ax.text(j,i,f"{int(matrix[i,j]):,}",ha="center",va="center",weight="bold",fontsize=16,color="white" if matrix[i,j]>matrix.max()*.6 else NAVY)
        ax.set_xticks([0,1],["Not flagged","Flagged"]);ax.set_yticks([0,1],["Not bankrupt","Bankrupt"]);ax.set_xlabel("Predicted class");ax.set_ylabel("Actual class")
        ax.set_title(f"{row.model}\nRecall {row.recall:.1%}  |  Precision {row.precision:.1%}")
    fig.suptitle("Test confusion matrices | thresholds fixed on validation",fontsize=15,fontweight="bold",x=.02,ha="left")
    finish(fig,out,"03_confusion.png")
    shap=pd.read_csv(p/"shap_global.csv").head(12).iloc[::-1]
    fig,ax=plt.subplots(figsize=(10,5.5),layout="constrained")
    ax.barh(shap.feature.str.replace("_"," "),shap.mean_abs_shap,color=GREEN);ax.grid(axis="x",alpha=.5);ax.set_axisbelow(True);ax.set_xlabel("Mean absolute TreeSHAP contribution (log-odds)");ax.set_title("XGBoost | most influential predictors on held-out test data",loc="left",fontsize=14)
    finish(fig,out,"04_global_shap.png")
    rid=summary["illustrative_true_positive_record"]
    if rid:
        lo=pd.read_csv(p/"shap_local.csv").query("record_id == @rid").nlargest(10,"abs_shap").sort_values("shap_log_odds")
        fig,ax=plt.subplots(figsize=(10,4.9),layout="constrained")
        ax.barh(lo.feature.str.replace("_"," "),lo.shap_log_odds,color=[AMBER if x>0 else GREEN for x in lo.shap_log_odds]);ax.axvline(0,color=NAVY,lw=1)
        ax.set_xlabel("TreeSHAP contribution to log-odds (right = higher score)")
        ax.set_title(f"Local explanation | illustrative test record {rid}",loc="left",fontsize=15)
        finish(fig,out,"05_local_shap.png")
    # EDA: inspect selected financial ratios in the training partition.
    from src.creditlens import load_raw,clean_raw,build_features,split_data,TARGET
    clean=clean_raw(load_raw(Path(root)/"data/raw/5year.arff")); x=build_features(clean); y=clean[TARGET]
    tr=split_data(y)["train"]; xx=x.iloc[tr]; yy=y.iloc[tr].to_numpy()
    selected=[("net_profit_to_assets","Net profit / assets"),("liabilities_to_assets","Liabilities / assets"),
              ("working_capital_to_assets","Working capital / assets"),("operating_profit_to_finance_costs","Operating profit / finance costs"),
              ("sales_growth_ratio","Sales growth ratio"),("quick_ratio","Quick ratio")]
    fig,axs=plt.subplots(2,3,figsize=(12,7),layout="constrained")
    for ax,(col,title) in zip(axs.flat,selected):
        series=xx[col]
        lo,hi=series.quantile([.01,.99])
        groups=[series[yy==k].dropna().clip(lo,hi) for k in [0,1]]
        boxes=ax.boxplot(groups,tick_labels=["Not bankrupt","Bankrupt"],patch_artist=True,showfliers=False,
                          medianprops={"color":NAVY,"linewidth":1.5})
        for box,color in zip(boxes["boxes"],[GREEN,AMBER]): box.set_facecolor(color);box.set_alpha(.5)
        ax.set_title(title,loc="left",fontsize=10);ax.grid(axis="y",alpha=.45)
    fig.suptitle("Training-only exploratory analysis | display clipped at 1st–99th percentiles",fontsize=15,fontweight="bold",x=.02,ha="left")
    finish(fig,out,"06_training_eda.png")
