# Case 3　LTC操作と終端ラベル直接学習

[Case 2](../case2/README.md) と同じLTC操作、探索、Actor更新を使い、Criticの教師値と抽出方法を [Case 1](../case1/README.md) にそろえる。

## Criticの学習

軌道で実際に得た角度とすべりの終端安全ラベルを、その軌道の各状態と実際の操作の組に割り当てる。twin Criticの予測と終端ラベルの平均二乗誤差を使う。初期状態専用バッファの直近20,000軌道から16件、全状態バッファの直近200,000状態から48件を抽出する。

2,000遷移がたまった後、Criticは5エピソードごと、ActorはCriticの4更新ごとに更新する。操作、時間刻み1秒、終了条件、7入力、物理条件の抽選範囲はCase 2と同じ。

## 実行と結果

リポジトリのルートで実行する。

```bash
python -B case3/train_actions.py \
  --settings action_settings_main01.json --seed 11 --episodes 3000000 \
  --workers 36 --log-dir case3/logs/main01_3000k
```

各実行のフォルダに `config.json`、`metrics.csv`、`learning.csv`、`tensorboard/`、ActorとCriticのチェックポイント `agent-*` を保存する。

- [300万エピソードの実行条件](logs/main01_3000k/1127_013003/config.json)
- [最終チェックポイント](logs/main01_3000k/1127_013003/agent-3000000)
- [初期点の推定安全確率のヒートマップ](logs/main01_3000k/1127_013003/evaluation/case3_actor_initial_safety_heatmap_3000000.png)

## 乱数seedによる安定性の確認

seed 1〜10を各100万エピソード、36ワーカーで順番に学習する。各seedは初期重みから始め、以後も操作設定・物理条件・学習条件は共通とする。学習後は、探索ノイズを外したActorを、評価seed `20261127` で生成する共通の4,096軌道で評価する。評価軌道の条件と物理パラメータの誤差はseed間で同じ組を使う。

```bash
python -B case3/run_seed_sweep.py
```

出力先は [logs/seed_01_10_1000k/](logs/seed_01_10_1000k/)。`progress.json` に現在のseedと完了済みseed、`seed_summary.csv` に角度・すべり・両方の安全率、各Q値のBrierスコア、初回操作量を記録する。`summary.json` にseed間の平均、標準偏差、最小値、最大値を保存する。各seedの `evaluation.csv` にはシナリオごとの評価結果が入る。
