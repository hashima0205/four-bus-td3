"""Build thesis-ready comparison tables from saved configs and checkpoint log data."""
import argparse
import csv
import json
from pathlib import Path

import pandas as pd

from plot_config import METHODS


def escape(value):
    return str(value).replace("%", r"\%").replace("&", r"\&").replace("_", r"\_")


def write_table(directory, stem, caption, rows):
    titles = [method[0] for method in METHODS.values()]
    with (directory / (stem + ".csv")).open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["項目", *titles])
        writer.writerows(rows)
    latex = [
        r"% プリアンブルに \usepackage{booktabs,tabularx} を追加",
        r"\begin{table}[tbp]", r"  \centering", f"  \\caption{{{caption}}}",
        f"  \\label{{tab:4bus-{stem.replace('_', '-')}}}", r"  \small",
        r"  \setlength{\tabcolsep}{3pt}",
        r"  \begin{tabularx}{\linewidth}{@{}p{.24\linewidth}*{4}{>{\raggedright\arraybackslash}X}@{}}",
        r"    \toprule",
        "    項目 & 固定ホライゾン & スケジューリング & スケジューリング\n"
        r"    （細分化） & ランダム化 \\",
        r"    \midrule",
    ]
    latex.extend("    " + " & ".join(map(escape, row)) + r" \\" for row in rows)
    latex.extend([r"    \bottomrule", r"  \end{tabularx}", r"\end{table}", ""])
    (directory / (stem + ".tex")).write_text("\n".join(latex), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    root = parser.parse_args().root
    data, directory = root / "data", root / "tables"
    directory.mkdir(parents=True, exist_ok=True)
    keys = list(METHODS)
    configs = [json.loads((data / method / "run_config.json").read_bytes()) for method in keys]
    records = [pd.read_csv(data / method / "checkpoints.csv").iloc[-1] for method in keys]
    base_time = records[0].elapsed_h
    devices = pd.read_csv(data / "comparison" / "checkpoint_storage_devices.csv")
    cuda = devices.groupby("method").cuda_used
    assert (cuda.nunique() == 1).all()
    gpu = ["NVIDIA RTX 2000 Ada" if cuda.any()[m] else "なし（CPU）" for m in keys]
    mae_path = data / "comparison" / "mae.csv"
    final_mae = [["未算出"] * 4 for _ in range(2)]
    if mae_path.is_file():
        mae = pd.read_csv(mae_path)
        final = mae.sort_values("episode").groupby("method").tail(1).set_index("method")
        final_mae = [[f'{final.loc[method, "mae_" + hazard]:.4f}' for method in keys]
                     for hazard in ("generator", "motor")]
    def shared(label, value):
        return [label, *([value] * 4)]

    write_table(directory, "training_conditions", "各手法の学習条件", [
        ["総エピソード数", *[f"{c['episodes'] // 10000}万" for c in configs]],
        ["学習段階数", "1", "4", "390", "—（毎軌道で抽選）"],
        ["各段階の評価時間 [s]", "380", "90／190／290／380", "1, 2, …, 390", "1～390（軌道ごと）"],
        ["各段階の評価終了時刻 [s]", "390", "100／200／300／390", "11, 12, …, 400", "11～400（軌道ごと）"],
        ["各段階のエピソード数", "200万", "80万／40万／40万／40万", "14,999／各1,250／1", "—"],
        ["各段階の配分 [%]", "100", "40／20／20／20", "2.9998／各0.25／0.0002", "—"],
        ["ランダム化の分布（評価時間）", "—", "—", "—", "正規乱数（平均380 s、標準偏差100 s）を1～390 sにクリップ"],
        shared("Criticの更新間隔", "10遷移につき1回"),
        shared("Actorの更新間隔", "Criticの4更新につき1回"),
        shared("並列計算数", 36),
        shared("学習率（Critic／Actor）", "0.0001／0.00001"),
        shared("隠れ層", "32、32ユニット"),
        shared("ミニバッチ／容量", "64／20万遷移"),
        shared("危険判定間隔", "1 s（最終ステップを短縮）"),
        shared("使用CPU", "AMD Threadripper PRO 7965WX"),
        ["学習器のGPU", *gpu],
        shared("乱数シード", 11),
    ])
    write_table(directory, "training_time_comparison", "累積学習時間と最終推定誤差の比較", [
        ["総遷移数", *[f"{row.cumulative_transitions:,}" for row in records]],
        ["Criticの総更新回数", *[f"{row.critic_updates:,}" for row in records]],
        ["Actorの総更新回数", *[f"{row.actor_updates:,}" for row in records]],
        ["総学習時間 [h]", *[f"{row.elapsed_h:.4f}" for row in records]],
        ["固定ホライゾンからの実測時間短縮率 [%]", *[f"{(1-row.elapsed_h / base_time) * 100:.2f}" for row in records]],
        ["脱調の最終MAE", *final_mae[0]],
        ["失速の最終MAE", *final_mae[1]],
    ])


if __name__ == "__main__":
    main()
