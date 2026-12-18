"""Render comparison tables and the validation appendix from calculated results."""
import argparse
import json
from pathlib import Path

import pandas as pd

from make_tables import write_table
from plot_config import METHODS

PACKAGE=Path(__file__).resolve().parents[1]
METHOD_NAMES={k:v[0] for k,v in METHODS.items()}
EXTRA={"fixed_resumed":"固定・再開あり・10遷移","fixed_step20":"固定・連続・20遷移"}


def fmt(value,count=4):
    return "未到達" if pd.isna(value) else f"{value:.{count}f}"


def make(root):
    data=root/"data"
    tables=root/"tables"
    tables.mkdir(parents=True,exist_ok=True)
    mc=json.loads((data/"monte_carlo"/"independent_mc_summary.json").read_bytes())
    compare=data/"comparison"
    all_mae=pd.read_csv(compare/"independent_mc_mae_all_variants.csv")
    main=pd.read_csv(compare/"independent_mc_mae_primary.csv")
    final=main.sort_values("episode").groupby("method").tail(1).set_index("method")
    boot=pd.read_csv(compare/"paired_mae_differences.csv")
    ab=pd.read_csv(root/"validation"/"initial_state_evaluation"/"methods_a_b_difference.csv").set_index("method")
    keys=list(METHODS)
    base=final.loc[keys[0],"elapsed_h"]
    columns=lambda name:[final.loc[m,name] for m in keys]
    write_table(tables,"training_conditions_validation","各手法の再確認後の学習条件",[
        ["総エピソード数","200万","200万","50万","50万"],
        ["学習段階数","1","4","390","毎軌道で抽選"],
        ["評価終了時刻 [s]","390","100／200／300／390","11～400、1秒刻み","11～400"],
        ["開放後の評価時間 [s]","380","90／190／290／380","1～390、1秒刻み","1～390"],
        ["配分","全数","40／20／20／20\x25","14,999／各1,250／1","正規（380, 100²）を1～390 sにクリップ"],
        ["並列計算","36 CPU","36 CPU","36 CPU","36 CPU"],
        ["学習器","GPU","CPU","GPU","GPU"],
        ["Critic更新間隔",*[str(int(x))+"遷移" for x in columns("update_interval")]],
        ["Actor更新間隔",*[str(int(x))+" Critic更新" for x in columns("policy_interval")]],
        ["乱数シード",*[str(int(x)) for x in columns("seed")]],
        ["リプレイ／ミニバッチ","20万／64","20万／64","20万／64","20万／64"],
        ["Critic／Actor学習率","0.0001／0.00001","0.0001／0.00001","0.0001／0.00001","0.0001／0.00001"],
    ])
    write_table(tables,"training_time_comparison_validation","実測学習時間と独立試行に対する最終推定誤差",[
        ["総遷移数",*[f"{int(x):,}" for x in columns("cumulative_transitions")]],
        ["Criticの総更新回数",*[f"{int(x):,}" for x in columns("critic_updates")]],
        ["Actorの総更新回数",*[f"{int(x):,}" for x in columns("actor_updates")]],
        ["実測時間 [h]",*[fmt(x) for x in columns("elapsed_h")]],
        ["固定比の実測短縮率 [\x25]",*[f"{(1-x/base)*100:.2f}" for x in columns("elapsed_h")]],
        ["脱調の最終MAE",*[fmt(x) for x in columns("mae_generator")]],
        ["失速の最終MAE",*[fmt(x) for x in columns("mae_motor")]],
    ])
    jointly=[]
    for name,g in main.groupby('method',sort=False):
        g=g.sort_values("episode")
        both=g[["mae_generator","mae_motor"]].max(axis=1)
        for level in [.025,.05,.075,.10,.15]:
            subset=g[both<=level]
            first=subset.iloc[0] if len(subset) else None
            jointly.append(dict(method=name,threshold=level,
                episode=None if first is None else int(first.episode),
                elapsed_h=None if first is None else first.elapsed_h,
                cumulative_transitions=None if first is None else int(first.cumulative_transitions),
                critic_updates=None if first is None else int(first.critic_updates),
                later_exceeded=None if first is None else bool(both[g.episode>first.episode].gt(level).any())))
    joint=pd.DataFrame(jointly)
    joint.to_csv(compare/"joint_common_mae_thresholds.csv",index=False)
    elapsed=sum(x.get("elapsed_s",0) for x in mc["sessions"] if x["event"]=="finish")
    lines=[
        "# 4.4.2 再確認と独立評価の結果","",
        "## 固定ホライゾンの旧図と再実行","",
        "旧図はCase 6の80万からの再開版（1202_201401）の200万保存点で、Actor出力を入れた双子Critic最小値。"
        "前回掲載用図は中断なしの10遷移版（1207_113412）の200万保存点で、行動0を使用した。"
        "行動入力を0で統一しても失速推定の全域平均絶対差は0.10160。旧モデルの行動0対Actor入力の差は0.00075。"
        "注目領域の旧実行での上昇は、再開前の40万→50万（0.174→0.856）に現れた。160万付近に共通の上昇は見られなかった。"
        "最初の80万軌道は同じ条件と安全ラベルだったが、実行間で完了順が異なり、学習デバイスにも差がある。"
        "個々の要因の寄与は分離できていない。","",
        "## モンテカルロ","",
        f"格子は51×51、各格子200回、独立seed {mc['seed']}。完了は{mc['trials']:,}件、有効{mc['valid_trials']:,}件、"
        f"失敗{mc['failures']:,}件。格子あたり有効{mc['minimum_cell_valid']}～{mc['maximum_cell_valid']}件。"
        f"ソルバーエラー{mc['solver_errors']:,}回、再抽選を実施した試行{mc['retried_trials']:,}件。"
        f"32 CPUワーカーでの本計算の実経過時間は{elapsed/3600:.4f} h。"
        f"標準誤差の最大は{mc['maximum_standard_error']:.4f}、95% Wilson区間幅の最大は{mc['max_wilson_interval_width']:.4f}。"
        "両要因を共通の吸収時点で判定した。","",
        "## 方法Bの最終MAE","",
        "MAEは、独立試行と同じ摂動後初期観測に対する行動0・双子最小値を試行ごとに求め、格子内で平均した推定値と安全ラベル率との差。"
        "全手法で同じ有効試行とセルを使用し、セルごとに等重み。","",
        "| 学習方法 | エピソード | 時間 [h] | Critic更新 | 脱調のMAE | 失速のMAE |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for name,desc in {**METHOD_NAMES,**EXTRA}.items():
        x=final.loc[name]
        suffix="（採用区間）" if name=="fixed_resumed" else ""
        lines.append(f"| {desc} | {int(x.episode):,} | {x.elapsed_h:.3f}{suffix} | {int(x.critic_updates):,} | {x.mae_generator:.4f} | {x.mae_motor:.4f} |")
    lines += ["","## 到達時点と変動","",
              "脱調と失速のMAEが同時に閾値以下になった最初の保存点を比較した。"
              "0.025・0.05・0.075・0.10・0.15の全水準の到達点、遷移数、更新数と、その後の再超過は `joint_common_mae_thresholds.csv` に保存。"
              "表は代表的な2水準。保存点間は補間していない。","",
              "| 学習方法 | MAE 0.05以下の初回 | MAE 0.10以下の初回 |",
              "| --- | --- | --- |"]
    for name,desc in METHOD_NAMES.items():
        values=[]
        for level in (.05,.10):
            g=joint[(joint.method==name)&(joint.threshold==level)].iloc[0]
            values.append("未到達" if pd.isna(g.episode) else
                          f"{int(g.episode):,}件 ／ {g.elapsed_h:.2f} h ／ {int(g.critic_updates):,}更新"
                          +("（後に再超過）" if bool(g.later_exceeded) else ""))
        lines.append(f"| {desc} | {values[0]} | {values[1]} |")
    lines+=["","## 学習過程とエピソード当たりの学習量","",
             "| 学習方法・実行 | 学習保存点 | 脱調MAE | 失速MAE |",
             "| --- | ---: | ---: | ---: |"]
    inspect={
        "fixed_resumed":[400_000,500_000,1_500_000,1_600_000,1_700_000],
        "fixed_horizon":[400_000,500_000,1_500_000,1_600_000,1_700_000],
        "fixed_step20":[1_500_000,1_600_000,1_700_000],
        "fine_scheduled_horizon":[300_000,350_000,400_000,450_000,500_000],
        "randomized_horizon":[50_000,100_000,200_000,300_000,500_000],
    }
    for name, episodes in inspect.items():
        by_episode=main.loc[main.method.eq(name)].set_index("episode")
        for ep in episodes:
            if ep in by_episode.index:
                row=by_episode.loc[ep]
                lines.append(f"| {({**METHOD_NAMES,**EXTRA})[name]} | {ep:,} | {row.mae_generator:.4f} | {row.mae_motor:.4f} |")
    lines += ["","全保存点のエピソード・時間・遷移・Critic更新で横軸を変えた比較図を収録。"
              "早い段階で分布に構造が見えることと、独立評価でMAEが小さくなることを分けて判断する。"]
    lines+=["","## 評価方法A/Bと双子出力","",
            "A/Bは同じモデルで、Aは基準時の観測、Bは摂動後の観測分布を使う。"
            "A/Bの差の大小は精度を示さないが、論文の『基準運転条件における摂動を平均した安全確率』に対応する主図にはBを推奨する。"
            "学習時にはターゲット双子の平均を使い、学習後の主比較では行動0・オンライン双子の最小値を全手法で固定した。"
            "平均の方が優れる条件も検討するため、各集約法の数値を併記した。","",
            "| 学習方法 | A/Bの全域平均絶対差（脱調／失速） | Bの最小値MAE（脱調／失速） | Bの双子平均MAE（脱調／失速） |",
            "| --- | --- | --- | --- |"]
    for name,desc in METHOD_NAMES.items():
        m=final.loc[name]
        average=all_mae.loc[all_mae.method.eq(name) & all_mae.episode.eq(m.episode)
                            & all_mae.action.eq("zero") & all_mae.aggregation.eq("mean")].iloc[0]
        d=ab.loc[name]
        lines.append(f"| {desc} | {d.generator_mean_abs:.4f}／{d.motor_mean_abs:.4f} | {m.mae_generator:.4f}／{m.mae_motor:.4f} | {average.mae_generator:.4f}／{average.mae_motor:.4f} |")
    lines+=["","## 推定差の不確実性と解釈","",
            "同一格子内の試行を全モデルで共有して再標本化し、ブートストラップ平均で中心化した差を反転して近似95%区間を得た。絶対値と有限試行に起因するブートストラップ分布の位置ずれも、未中心化の区間とともにCSVに保存した。"
            "下表は主4手法の最終MAE差（左−右）。これはモンテカルロ有限試行による変動であり、学習シード間の変動は含まない。","",
            "| 比較 | 脱調の差と95%区間 | 失速の差と95%区間 |",
            "| --- | --- | --- |"]
    pairs=boot.query("estimate_a=='zero_minimum' and estimate_b=='zero_minimum'")
    for (a,b),g in pairs.groupby(["method_a","method_b"],sort=False):
        hazard=g.set_index("hazard")
        values=[f"{hazard.loc[k,'mae_difference']:+.4f} [{hazard.loc[k,'low95']:+.4f}, {hazard.loc[k,'high95']:+.4f}]" for k in ("generator","motor")]
        lines.append(f"| {METHOD_NAMES[a]} − {METHOD_NAMES[b]} | {values[0]} | {values[1]} |")
    lines += ["","## 論文掲載の判断","",
              "固定の旧実行は、40万から50万の間に失速MAEが0.1038から0.0487へ低下し、160万よりはるか前に改善した。"
              "旧実行の最終MAEは0.0241／0.0192で、連続版の0.0438／0.1022との差は独立評価でも確認できた。"
              "同一エピソード数の主比較では4段階スケジューリングが連続固定版より両要因の最終MAEが低く、遷移数と実測時間も少なかった。"
              "細分化とランダム化は4段階版の最終精度に達しておらず、比較結果は誤差水準に依存する。"
              "ランダム化は両要因MAE0.10以下へ350,000エピソードで初到達し、細分化の500,000より早い段階だった。"
              "実測時間は逆で、細分化5.07 h、ランダム化5.70 hだった。"
              "0.05以下に達した主比較は4段階版のみ。","",
              "4条件の比較では元の連続10遷移固定ホライゾンを維持し、旧再開版と20遷移版を固定方式の感度分析に併記する。"
              "主図には独立モンテカルロの全領域図、方法Bの最終分布、エピソード数・遷移数・更新回数・時間に対するMAEを使用できる。"
              "従来の方法Aの図を残す際は、キャプションに基準初期観測の条件を付ける。"
              "細分化とランダム化は総エピソード数、評価終了時刻の範囲・割当が4段階版と異なる。"
              "CPU/GPU差のある実測時間と総更新量は区別する。4条件のシードは11のみで、段階細分化単独の効果と他シードでの再現性は、"
              "総エピソード数・ホライゾン範囲・学習デバイスをそろえた対照実行で検証する。",""]
    (root/"results_summary_validation.md").write_text("\n".join(lines),encoding="utf-8")
    index = [
        "# 4.4.2 再確認・独立評価の掲載候補", "",
        "前回の図一覧は履歴として保存した。この資料の画像はPNG（600 dpi）とPDFの同名ファイル。"
        "独立画像のキャプションはOverleafで指定し、個別図の色尺度は共通の色尺度単体を利用できる。", "",
        "| 用途 | 保存先 | 推奨キャプション | LaTeXラベル |",
        "| --- | --- | --- | --- |",
        "| 独立参照 | `figures/monte_carlo/combined/monte_carlo_safety_probability.pdf` | 独立モンテカルロによる単回線開放後380秒の安全確率。左は脱調、右は失速。 | `fig:4bus-independent-mc` |",
        "| 対エピソード数 | `figures/comparison/mae_vs_episodes.pdf` | 学習エピソード数と独立試行に対する安全確率の平均絶対誤差。 | `fig:4bus-independent-mae-episodes` |",
        "| 対実測時間 | `figures/comparison/mae_vs_training_time.pdf` | 実測累積学習時間と安全確率の平均絶対誤差。 | `fig:4bus-independent-mae-time` |",
        "| 対遷移数 | `figures/comparison/mae_vs_transitions.pdf` | 累積遷移数に対する安全確率の平均絶対誤差。 | `fig:4bus-independent-mae-transitions` |",
        "| 対更新回数 | `figures/comparison/mae_vs_critic_updates.pdf` | 累積Critic更新回数に対する安全確率の平均絶対誤差。 | `fig:4bus-independent-mae-critic-updates` |",
        "| 固定の感度 | `validation/fixed_horizon/fixed_runs_2000k.pdf` | 固定ホライゾンで得られた200万エピソード時点の推定分布の実行間比較。 | `fig:4bus-fixed-run-sensitivity` |", "",
        "## 全ファイル", "",
        "- [元結果の再確認](validation/figure_list_existing.md)",
        "- [Critic評価方法別の独立画像](validation/figure_list_individual.md)。Driveの `validation/critic_evaluation/individual_modes/` の手法別ZIPに同じ階層で格納。",
        "- [独立モンテカルロとMAE](validation/figure_list_mc.md)", "",
    ]
    (root/"figure_list_validation.md").write_text("\n".join(index),encoding="utf-8")



def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root",type=Path,default=PACKAGE)
    make(parser.parse_args().root)


if __name__=="__main__":
    main()
