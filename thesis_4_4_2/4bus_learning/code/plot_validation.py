"""Plot the validation studies from saved arrays and CSVs, without model inference."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

import plot as paper
import plot_config as style

PACKAGE = Path(__file__).resolve().parents[1]
FIXED = {
    "fixed_resumed": ("再開あり・10遷移", "#D55E00", "--", "s"),
    "fixed_horizon": ("連続実行・10遷移", "#0072B2", "-", "o"),
    "fixed_step20": ("連続実行・20遷移", "#009E73", "-.", "^"),
}
LABELS = {k:v[0] for k,v in {**style.METHODS, **FIXED}.items()}
AGGREGATIONS = ("第1 Critic", "第2 Critic", "平均", "最小値")
PROB_COLOR = "安全確率"
FIGURES = []


def register(fig, target, root):
    target.parent.mkdir(parents=True, exist_ok=True)
    paper.write_images(fig, target)
    paper.plt.close(fig)
    FIGURES.append(target.relative_to(root).as_posix())


def own_plot_dir(path):
    path.mkdir(parents=True, exist_ok=True)
    return path


def configure():
    paper.plt.rcParams.update({
        "font.family":style.FONT,"font.size":style.FONT_SIZE,"mathtext.fontset":"cm",
        "axes.linewidth":style.AXIS_WIDTH,"axes.unicode_minus":False,
        "xtick.major.size":style.TICK_LENGTH,"ytick.major.size":style.TICK_LENGTH,
        "xtick.major.width":style.TICK_WIDTH,"ytick.major.width":style.TICK_WIDTH,
        "pdf.fonttype":42,"ps.fonttype":42,
    })


def montage(root, target, array, grid, column_titles, row_titles):
    rows, columns = array.shape[:2]
    width = 174 if columns >= 4 else 165
    height = 23 + (31 if columns >= 4 else 39) * rows
    chart_width = (width-38)/columns
    chart_height = 24 if columns >= 4 else 31
    for labelled in (True, False):
        fig = paper.figure((width,height))
        for row in range(rows):
            for col in range(columns):
                values=array[row,col]
                if not np.isfinite(values).any():
                    continue
                x=21+col*chart_width
                y=height-11-chart_height-row*(chart_height+7)
                ax=paper.axes(fig,(x,y,chart_width-7.5,chart_height))
                paper.panel(ax,grid,values,xticks=row==rows-1,yticks=col==0,font=style.SMALL_FONT)
                if row==0 and labelled:
                    ax.set_title(column_titles[col],fontsize=style.FONT_SIZE,pad=3)
                if col==0 and labelled:
                    fig.text(10.4/width,(y+chart_height/2)/height,row_titles[row],
                             ha="center",va="center",rotation=90,fontsize=style.SMALL_FONT)
        fig.text(3.7/width,.5,style.Y_LABEL,rotation=90,ha="center",va="center",fontsize=style.SMALL_FONT)
        fig.text(.50,.027,style.X_LABEL,ha="center",va="center",fontsize=style.SMALL_FONT)
        bar_bottom=height-11-chart_height-(rows-1)*(chart_height+7)
        paper.add_colorbar(fig,(width-15,bar_bottom,2.5,height-11-bar_bottom),style.SMALL_FONT)
        suffix="" if labelled else "_unlabeled"
        register(fig,target.with_name(target.name+suffix),root)


def pair_and_individual(root,directory,name,grid,q,method,episode):
    paper.pair(root,directory,name,grid,q,method,episode)
    paper.individual(root,directory,name,grid,q,method,episode)
    for row in paper.INDEX:
        FIGURES.append(row[0])
    paper.INDEX.clear()


def at(data,episode,action=0,aggregation=3):
    select=np.flatnonzero(data["episode"]==episode)
    if len(select)!=1:
        raise ValueError(f"No unique checkpoint at {episode}")
    return data["output"][select[0],action,aggregation]


def label(n):
    return f"{n//10_000}万"


def first_phase(root):
    validation=root/"validation"
    source=validation/"critic_evaluation"
    dataset={p.name.removesuffix("_evaluation_a.npz"):dict(np.load(p))
             for p in source.glob("*_evaluation_a.npz")}
    shared=next(iter(dataset.values()))
    grid=paper.grid_edges(shared["pm_mw"]),paper.grid_edges(shared["nominal_motor_ratio"])
    fixed=validation/"fixed_horizon"
    critic=validation/"critic_evaluation"
    initial=validation/"initial_state_evaluation"
    own_plot_dir(root/"figures"/"comparison")
    for name in FIXED:
        d=dataset[name]
        pair_and_individual(root,fixed/"final",f"{name}_2000k",grid,at(d,2_000_000),LABELS[name],"200万エピソード")
        for i in range(0,len(d["episode"]),5):
            eps=d["episode"][i:i+5]
            block=np.stack([at(d,n) for n in eps],axis=1)
            montage(root,fixed/"progress"/f"{name}_{eps[0]//1000}k_to_{eps[-1]//1000}k",
                    block,grid,[label(n) for n in eps],("脱調","失速"))
    final=np.stack([at(dataset[k],2_000_000) for k in FIXED],axis=1)
    montage(root,fixed/"fixed_runs_2000k",final,grid,[LABELS[k] for k in FIXED],("脱調","失速"))
    for hazard,suffix in enumerate(style.SUFFIXES):
        for episodes in (range(1_200_000,1_600_001,100_000),range(1_700_000,2_000_001,100_000)):
            values=np.stack([[at(dataset[key],n)[hazard] for n in episodes] for key in FIXED])
            montage(root,fixed/f"fixed_runs_{episodes[0]//1000}k_to_{episodes[-1]//1000}k_{suffix}",
                    values,grid,[label(n) for n in episodes],[LABELS[k] for k in FIXED])
    for name, data in dataset.items():
        final=data["output"][-1]
        for action, action_name in enumerate(("行動0","Actor出力")):
            montage(root,critic/"methods"/f"{name}_{'zero' if action==0 else 'actor'}",
                    final[action].transpose(1,0,2,3),grid,AGGREGATIONS,("脱調","失速"))
        montage(root,critic/"actions"/f"{name}_actions_minimum",
                final[:,3].transpose(1,0,2,3),grid,("行動0","Actor出力"),("脱調","失速"))
    for method,episodes in {
        "fine_scheduled_horizon":(300_000,350_000,400_000,450_000,500_000),
        "randomized_horizon":(50_000,100_000,200_000,300_000,500_000),
    }.items():
        d=dataset[method]
        montage(root,initial/f"{method}_checkpoint_sequence",np.stack([at(d,n) for n in episodes],axis=1),
                grid,[label(n) for n in episodes],("脱調","失速"))
    return dataset,grid


def individual_critic_modes(root, dataset, grid):
    base=root/"validation"/"critic_evaluation"/"individual_modes"
    for name,data in dataset.items():
        ep = data["episode"][-1]
        for i,action in enumerate(("zero","actor")):
            for j,estimator in enumerate(("first","second","mean","minimum")):
                paper.individual(root,base/name,f"{name}_{action}_{estimator}",grid,
                                 data["output"][-1,i,j],LABELS[name],f"{ep//10_000}万エピソード")
    FIGURES.extend(r[0] for r in paper.INDEX)
    paper.INDEX.clear()


def mae_plot(root,directory,stem,frame,x,methods):
    xlabel,divide = {
        "episode":(r"学習エピソード数 [$10^4$]",1e4),
        "elapsed_h":("累積学習時間 [h]",1.),
        "cumulative_transitions":(r"累積遷移数 [$10^8$]",1e8),
        "critic_updates":(r"累積Critic更新回数 [$10^7$]",1e7),
    }[x]
    for selected, labelled in [((0,),False),((1,),False),((0,1),True),((0,1),False)]:
        fig=paper.figure((166,81) if len(selected)>1 else (109,81))
        for position,j in enumerate(selected):
            ax=paper.axes(fig,(15+80*position,23,62 if len(selected)>1 else 87,49))
            for key,(name,color,linestyle,marker) in methods.items():
                if key=="fixed_resumed" and x=="elapsed_h":
                    name="再開あり（採用区間）"
                data=frame[frame.method==key].sort_values("episode")
                ax.plot(data[x]/divide,data["mae_"+style.SUFFIXES[j]],label=name,color=color,
                        linestyle=linestyle,marker=marker,markersize=2.9,linewidth=1.1)
            ax.set_xlabel(xlabel)
            ax.set_ylabel("平均絶対誤差（MAE）")
            ax.set_xlim(left=0)
            ax.set_ylim(bottom=0)
            ax.grid(axis="y",alpha=.28,linewidth=.4)
            if labelled:
                ax.set_title(style.HAZARDS[j],fontsize=style.FONT_SIZE,pad=3)
        handles, labels=ax.get_legend_handles_labels()
        fig.legend(handles,labels,loc="lower center",bbox_to_anchor=(.5,.008),ncol=2,
                   fontsize=style.SMALL_FONT,frameon=False)
        tail = "_" + style.SUFFIXES[selected[0]] if len(selected)==1 else "" if labelled else "_unlabeled"
        register(fig,directory/(stem+tail),root)


def second_phase(root,dataset,grid):
    data=root/"data"
    out=root/"figures"
    grid_data=data/"monte_carlo"/"independent_monte_carlo_grid.npz"
    with np.load(grid_data) as result:
        pair_and_individual(root,out/"monte_carlo","monte_carlo_safety_probability",grid,
                            result["probability"],"独立モンテカルロシミュレーション","")
    validation=root/"validation"
    for method in style.METHODS:
        with np.load(data/"comparison"/f"criterion_b_{method}.npz") as outputs:
            row=-1
            a=dataset[method]["output"][-1,0,3]
            b=outputs["output"][row,0,3]
            montage(root,validation/"initial_state_evaluation"/f"{method}_a_b",
                    np.stack((a,b),axis=1),grid,("基準状態","摂動平均"),("脱調","失速"))
            paper.individual(root,validation/"initial_state_evaluation"/"condition_b",
                             f"{method}_condition_b",grid,b,LABELS[method],
                             f"{outputs['episode'][row]//10_000}万エピソード")
            FIGURES.extend(r[0] for r in paper.INDEX)
            paper.INDEX.clear()
    frame=pd.read_csv(data/"comparison"/"independent_mc_mae_primary.csv")
    for label,x in (("episodes","episode"),("training_time","elapsed_h"),
                    ("transitions","cumulative_transitions"),("critic_updates","critic_updates")):
        mae_plot(root,out/"comparison",f"mae_vs_{label}",frame,x,style.METHODS)
        mae_plot(root,validation/"fixed_horizon",f"fixed_runs_mae_vs_{label}",frame,x,FIXED)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root",type=Path,default=PACKAGE)
    parser.add_argument("--phase",choices=("existing","mc","individual","all"),default="all")
    args=parser.parse_args()
    root=args.root.resolve()
    configure()
    if args.phase in ("mc","individual"):
        dataset={p.name.removesuffix("_evaluation_a.npz"):dict(np.load(p))
                 for p in (root/"validation/critic_evaluation").glob("*_evaluation_a.npz")}
        d=next(iter(dataset.values()))
        grid=(paper.grid_edges(d["pm_mw"]),paper.grid_edges(d["nominal_motor_ratio"]))
    else:
        dataset,grid=first_phase(root)
    if args.phase in ("all","individual"):
        individual_critic_modes(root,dataset,grid)
    if args.phase in ("all","mc"):
        second_phase(root,dataset,grid)
    suffix="" if args.phase=="all" else "_"+args.phase
    title="# 再確認と独立評価の図一覧\n\n各行に同名の600 dpi PNGとPDF。結合図の \x60_unlabeled\x60 はパネル名なし。独立図はファイル名で識別する。掲載候補は結果整理を参照。\n\n"
    titles=[f"- \x60{p}.png\x60 ／ \x60{p}.pdf\x60" for p in FIGURES]
    (root/"validation"/f"figure_list{suffix}.md").write_text(title+"\n".join(titles)+"\n",encoding="utf-8")


if __name__=="__main__":
    main()
