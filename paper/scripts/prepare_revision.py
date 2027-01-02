"""Format existing results and redraw selected figures without fitting or testing."""
from pathlib import Path
import csv
import math
import shutil
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]
PAPER = ROOT / "paper"
TABLE = PAPER / "revision_tables"
FIG = PAPER / "revision_figures"
TABLE.mkdir(exist_ok=True)
FIG.mkdir(exist_ok=True)

def read(path):
    with (ROOT / path).open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))

def num(x, digits=4):
    if x is None or x == "" or not math.isfinite(float(x)):
        return "--"
    v=float(x)
    if 0 < abs(v) < 0.5 * 10**(-digits):
        return f"{v:.6f}"
    return f"{v:.{digits}f}"

def prob(x):
    if x is None or x == "":
        return "--"
    return r"$<0.0001$" if float(x) < 0.0001 else num(x)

def table(name, caption, label, head, rows, spec):
    lines = [r"\begin{table*}[t]", r"\centering", r"\caption{" + caption.replace("%",r"\%") + "}",
             r"\label{tab:" + label + "}", r"\footnotesize",
             r"\begin{tabular}{" + spec + "}", r"\toprule",
             " & ".join(h.replace("%",r"\%") for h in head) + r" \\", r"\midrule"]
    lines += [" & ".join(map(str, row)) + r" \\" for row in rows]
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table*}"]
    (TABLE / (name + ".tex")).write_text("\n".join(lines) + "\n", encoding="utf-8")

names = {
    "p0_never":"P0 Never", "p1_fixed":"P1 Fixed", "p2_drift_only":"P2 KS",
    "p3_shap_magnitude":"P3 Magnitude", "p4_shap_rank":"P4 Rank",
    "p5_dis_fused":"P5 DIS", "p6_performance_drop":"P6 Performance",
    "p7_weighted_ks":"P7 Weighted KS", "p8_random_budget":"P8 Random",
    "p9_shap_loss":"P9 SHAP loss", "p10_adwin":"P10 ADWIN",
    "p11_ddm":"P11 DDM", "p12_kswin":"P12 KSWIN",
    "p13_page_hinkley":"P13 Page-Hinkley", "p14_oracle":"P14 Oracle",
    "p5_wstat_only":"Weighted KS ablation"
}
names.update({"p5_stat_only":"Unweighted KS ablation",
              "p5_mag_only":"Magnitude ablation"})
summary = "results/budget_curves_mixed_decoupled_s4000_4029_confirmatory_summary.csv"
rows = {r["policy"]:r for r in read(summary)}
chosen = ["p1_fixed","p2_drift_only","p5_dis_fused","p7_weighted_ks",
          "p8_random_budget","p10_adwin","p11_ddm","p13_page_hinkley"]
table("main", "Descriptive decoupled results. AUC is the mean accuracy across budgets. Coverage is the fraction of streams near four retrains or the fraction of budget points covered, respectively.",
      "main", ["Policy","Acc@3","Acc@4","Acc@5","AUC","Near@4","Budget coverage"],
      [[names[p]] + [num(rows[p][k]) for k in
        ["acc_at_3","acc_at_4","acc_at_5","curve_auc","near_4","auc_cov"]] for p in chosen],
      "lrrrrrr")

strict = read("results/budget_curves_mixed_decoupled_s4000_4029_confirmatory_tests.csv")
relaxed = read("results/decoupled_RELAXED_exploratory_tests.csv")
selected = []
for a in ["p5_dis_fused","p7_weighted_ks"]:
    for b in ["p1_fixed","p8_random_budget","p10_adwin","p11_ddm","p13_page_hinkley","p2_drift_only"]:
        for metric in ["acc@4","auc"]:
            if b == "p11_ddm" and metric == "auc":
                continue
            source = relaxed if b == "p2_drift_only" else strict
            r = next(r for r in source if r["ref"]==a and r["vs"]==b and r["metric"]==metric)
            selected.append((a,b,metric,r,b == "p2_drift_only"))
for exploratory, name in [(False,"paired_confirmatory"),(True,"paired_exploratory")]:
    rr=[]
    for a,b,m,r,e in selected:
        if e != exploratory:
            continue
        rr.append([names[a],names[b], "Acc@4" if m=="acc@4" else "AUC",
                   num(r["diff_mean"]), "["+num(r["ci_95_lo"])+", "+num(r["ci_95_hi"])+"]",
                   prob(r["p_holm"]),r["n"]])
    cap = ("Exploratory paired comparisons with unweighted KS after relaxing coverage."
           if exploratory else "Confirmatory paired comparisons with fixed and random schedules. Differences are first policy minus second. Intervals are 95% bootstrap intervals and p values retain the original Holm adjustment.")
    table(name,cap,name,["First","Second","Metric","Difference","95% CI","Holm p","n"],rr,"lllrrrl")

paired_rows=[]
for a,b,m,r,e in selected:
    if b == "p2_drift_only":
        continue
    paired_rows.append([names[a],names[b],"Acc@4" if m=="acc@4" else "AUC",
                        num(r["diff_mean"]),"["+num(r["ci_95_lo"])+", "+num(r["ci_95_hi"])+"]",
                        prob(r["p_holm"]),r["n"]])
table("paired_confirmatory", "Confirmatory paired differences are first policy minus second. Intervals are 95% bootstrap intervals. DDM AUC comparisons were dropped for coverage. Holm values retain the original adjustment. Other comparisons are in the supplement.",
      "paired_confirmatory",["First","Second","Metric","Difference","95% CI","Holm p","n"],paired_rows,"lllrrrl")

vis = {r["generator"]:r for r in read("results/v4/visibility_rule_check.csv")}
std=[]
for gen, label in [("sea","SEA"),("agrawal","Agrawal"),("hyperplane","Hyperplane"),("rbf","RBF")]:
    s={r["policy"]:r for r in read(f"results/v4/budget_{gen}_summary.csv")}
    v=vis[gen]
    std.append([label, v["classified_covariate_visible"]+"/"+v["total_change_points"]] +
        [num(s[p]["acc_at_4"])+" ("+num(s[p]["near_4"])+")"
         for p in ["p1_fixed","p2_drift_only","p5_dis_fused","p7_weighted_ks","p13_page_hinkley"]])
table("standard","Descriptive standard-generator results. Entries are Acc@4 with near@4 coverage in parentheses. Visible change points use the covariate criterion.",
      "standard",["Generator","Visible","P1","P2","P5","P7","P13"],std,"llrrrrr")
real=[]
for r in read("results/v4/real_replicates_summary.csv"):
    if r["policy"] in ["p1_fixed","p2_drift_only","p5_dis_fused","p7_weighted_ks"]:
        real.append([("ELEC2" if r["dataset"]=="electricity" else "Weather"),names[r["policy"]],
                     "["+num(r["acc@4_min"])+", "+num(r["acc@4_max"])+"]",
                     num(r["near@4_mean"])])
table("real","Descriptive sensitivity across overlapping real-stream slices. Ranges span five slices. Coverage is averaged across slices.",
      "real",["Dataset","Policy","Acc@4 range","Mean near@4"],real,"llrr")

# Full comparisons and equivalence summaries are typeset separately.
def supplement_block(title, records, columns, kind):
    if not records:
        return r"\paragraph{"+title+r".} No eligible comparisons."
    out=[r"\subsection*{"+title+"}",r"\begin{longtable}{llllrrr}",
         r"\caption{"+title+r".}\\",r"\toprule",
         r"First & Second & Metric & $n$ & Difference & Interval & "+("Holm $p$" if kind=="test" else "Verdict")+r" \\",
         r"\midrule\endhead"]
    for r in records:
        a=names.get(r["ref"],r["ref"]); b=names.get(r["vs"],r["vs"])
        metric={"auc":"AUC","acc@4":"Acc@4"}.get(r["metric"],r["metric"])
        if kind=="test":
            out.append(" & ".join([a,b,metric,r.get("n","--"),num(r.get("diff_mean")),
                       "["+num(r.get("ci_95_lo"))+", "+num(r.get("ci_95_hi"))+"]",
                       prob(r.get("p_holm"))])+r" \\")
        else:
            verdict={"equivalence supported":"Within margin","not supported":"Criterion unmet",
                     "not interpretable (interpolated)":"Ineligible"}.get(r["verdict"],r["verdict"])
            out.append(" & ".join([a,b,metric,r.get("n_observed",r.get("n_streams","--")),
                       num(r.get("diff_mean"),5), "["+num(r.get("ci_90_lo"),5)+", "+num(r.get("ci_90_hi"),5)+"]",
                       verdict])+r" \\")
    return "\n".join(out+[r"\bottomrule",r"\end{longtable}"])

blocks=[]
def planned_decoupled(r):
    return not (r["ref"]=="p5_wstat_only" and r["vs"]=="p2_drift_only")
blocks.append(supplement_block("Confirmatory decoupled comparisons",[r for r in strict if planned_decoupled(r)],[],"test"))
blocks.append(supplement_block("Exploratory decoupled comparisons at strict coverage",[r for r in strict if not planned_decoupled(r)],[],"test"))
blocks.append(supplement_block("Exploratory decoupled comparisons",relaxed,[],"test"))
def dropped_block(title, records):
    if not records:
        return r"\paragraph{"+title+r".} No eligible comparisons."
    out=[r"\subsection*{"+title+"}",r"\begin{longtable}{llll}",
         r"\caption{"+title+r".}\\",
         r"\toprule First & Second & Metric & Reason \\ \midrule\endhead"]
    for r in records:
        a=names.get(r["ref"],r["ref"].replace("_",r"\_"))
        b=names.get(r["vs"],r["vs"].replace("_",r"\_"))
        out.append(" & ".join([a,b,{"auc":"AUC","acc@4":"Acc@4"}.get(r["metric"],r["metric"]),"Coverage"])+r" \\")
    return "\n".join(out+[r"\bottomrule\end{longtable}"])
blocks.append(dropped_block("Dropped decoupled comparisons",
              read("results/budget_curves_mixed_decoupled_s4000_4029_confirmatory_dropped_tests.csv")))
gen_names={"sea":"SEA","agrawal":"Agrawal","hyperplane":"Hyperplane","rbf":"RBF"}
for gen in ["sea","agrawal","hyperplane","rbf"]:
    blocks.append(supplement_block("Confirmatory "+gen_names[gen]+" comparisons",
                  read(f"results/v4/budget_{gen}_tests.csv"),[],"test"))
    blocks.append(supplement_block("Exploratory "+gen_names[gen]+" comparisons",
                  read(f"results/v4/budget_{gen}_relaxed_tests.csv"),[],"test"))
    drops=read(f"results/v4/budget_{gen}_dropped_tests.csv")
    blocks.append(dropped_block("Dropped "+gen_names[gen]+" comparisons",drops))
blocks.append(supplement_block("Post hoc decoupled equivalence",read("results/v4/tost_v3.csv"),[],"tost"))
standard_tost=read("results/v4/tost_7000.csv")
for gen in ["sea","agrawal","hyperplane","rbf"]:
    blocks.append(supplement_block("Exploratory "+gen_names[gen]+" equivalence",
                  [r for r in standard_tost if r["generator"]==gen],[],"tost"))
for label, path in [("Decoupled",summary)]+[
        (gen_names[g],f"results/v4/budget_{g}_summary.csv")
        for g in ["sea","agrawal","hyperplane","rbf"]]:
    out=[r"\subsection*{"+label+r" coverage}",r"\begin{longtable}{lrr}",
         r"\caption{"+label+r" coverage.}\\",
         r"\toprule Policy & Near@4 & Budget coverage \\ \midrule\endhead"]
    for r in read(path):
        out.append(" & ".join([names.get(r["policy"],r["policy"].replace("_",r"\_")),
                   num(r["near_4"]),num(r["auc_cov"])])+r" \\")
    blocks.append("\n".join(out+[r"\bottomrule\end{longtable}"]))
(TABLE/"supplement_blocks.tex").write_text("\n\n".join(blocks),encoding="utf-8")

plt.rcParams.update({"font.size":9,"axes.labelsize":9,"xtick.labelsize":8,"ytick.labelsize":9,
                     "legend.fontsize":8,"pdf.fonttype":42,"axes.linewidth":.7})
for stem in ["fig1_pipeline","fig3_decoupled_accuracy"]:
    shutil.copyfile(PAPER/"figures"/(stem+".pdf"),FIG/(stem+".pdf"))

from matplotlib.patches import FancyBboxPatch
fig,ax=plt.subplots(figsize=(7.16,1.75))
ax.axis("off")
ax.set(xlim=(0,10),ylim=(0,2))
ax.text(2.5,1.82,"Coupled design",ha="center",weight="bold")
ax.text(7.5,1.82,"Decoupled design",ha="center",weight="bold")
for x,y,title,subtitle,color in [
    (.3,.65,"All features","Concept and background roles can change","#D55E00"),
    (5.3,1.1,"Concept pool: 0–5","Informative features selected here","#0072B2"),
    (5.3,.3,"Background pool: 6–14","Background shifts restricted here","#009E73")]:
    ax.add_patch(FancyBboxPatch((x,y),4.4,.58,boxstyle="round,pad=0.04",
                 facecolor="white",edgecolor=color,linewidth=1))
    ax.text(x+.15,y+.37,title,color=color,weight="bold",va="center")
    ax.text(x+.15,y+.15,subtitle,va="center",fontsize=8)
fig.savefig(FIG/"fig2_generator_design.pdf",bbox_inches="tight",pad_inches=.08)
plt.close(fig)

fig,ax=plt.subplots(figsize=(7.16,3.9))
plotrows=[(a,b,r,e) for a,b,m,r,e in selected if m=="acc@4"]
for i,(a,b,r,e) in enumerate(plotrows):
    col="#D55E00" if e else "#0072B2"
    ax.plot([float(r["ci_95_lo"]),float(r["ci_95_hi"])],[i,i],color=col,lw=1.6)
    ax.plot(float(r["diff_mean"]),i,"s" if e else "o",color=col,ms=4)
ax.set_yticks(range(len(plotrows)),[names[a]+" − "+names[b] for a,b,_,_ in plotrows])
ax.invert_yaxis()
ax.axvline(0,color=".35",ls=":",lw=.8)
ax.set_xlabel("Paired Acc@4 difference (95% interval)")
ax.grid(axis="x",alpha=.2)
fig.subplots_adjust(left=.36,right=.98,bottom=.16,top=.98)
fig.savefig(FIG/"fig4_paired_effects.pdf")
plt.close(fig)

src=read("results/v4/dose_response_summary.csv")
q=sorted([r for r in src if r["policy"]=="p7_weighted_ks"],key=lambda r:float(r["c"]))
fig,ax=plt.subplots(figsize=(3.5,2.65))
x=[float(r["c"]) for r in q]
counts=[]
for c in x:
    rr=read(f"results/v4/dose_{c}_metrics.csv")
    counts.append(sum(r["policy"]=="p7_weighted_ks" and r["cp_recall_invis"]!="" for r in rr))
ax.plot(x,[float(r["invisible recall at budget ~4"]) for r in q],"o-",label="P7",color="#0072B2")
ax.plot(x,[float(r["chance level"]) for r in q],"s--",label="Chance",color=".45")
ax.set_xticks(x,[f"{c:g}\n(n={n})" for c,n in zip(x,counts)])
ax.set(xlabel="Coupling",ylabel="Invisible change-point recall",ylim=(0,1))
ax.legend(loc="upper left",frameon=False)
ax.grid(alpha=.15)
fig.subplots_adjust(left=.19,right=.97,bottom=.25,top=.96)
fig.savefig(FIG/"fig6_dose_response.pdf")
plt.close(fig)

fig,ax=plt.subplots(figsize=(3.5,2.5))
paths=["results/budget_curves_mixed_s3000_3029_confirmatory_summary.csv",summary]
for i,p in enumerate(paths):
    r=next(r for r in read(p) if r["policy"]=="p7_weighted_ks")
    ax.bar(i-.17,float(r["cp_recall_invis"]),width=.32,color="#0072B2",label="P7" if i==0 else None)
    ax.bar(i+.17,float(r["chance_recall"]),width=.32,color=".65",hatch="//",label="Chance" if i==0 else None)
ax.set_xticks([0,1],["Coupled","Decoupled"])
ax.set(ylabel="Invisible change-point recall",ylim=(0,1.08))
ax.legend(frameon=False,loc="upper right")
fig.tight_layout()
fig.savefig(FIG/"fig5_recall_contrast.pdf")
plt.close(fig)
