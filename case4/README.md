# Case 4　ホライゾンを段階的に延ばすTD3

[Case 2](../case2/README.md) の1ステップTD3を使い、ホライゾンを短い段階から長い段階へ延ばす。リプレイに2,000遷移がたまった後、環境の遷移10件につきCriticを1回更新する。各更新では遷移バッファから64件を一様抽出する。軌道の完了時に該当回数の更新をまとめて行い、10件に満たない端数は次の軌道や段階へ繰り越す。ActorはCriticの4更新ごとに更新する。操作 `ΔV3o`、探索、角度とすべりの危険閾値はCase 2と同じ。

## ホライゾン

事前計算は10秒。総エピソード数の15%を最初の3段階にそれぞれ割り当て、小数部分を切り捨てる。残りは第4段階に割り当て、0件の段階は飛ばす。時刻はシミュレーション開始から数える。

| 段階 | 終了時刻 | 障害発生後の長さ | 100万エピソードの場合の割当 | 累積エピソード数 |
| --- | ---: | ---: | ---: | ---: |
| 1 | 100秒 | 90秒 | 150,000 | 150,000 |
| 2 | 200秒 | 190秒 | 150,000 | 300,000 |
| 3 | 300秒 | 290秒 | 150,000 | 450,000 |
| 4 | 390秒 | 380秒 | 550,000 | 1,000,000 |

各段階の全エピソードが完了してから次の段階の軌道を発行する。Actor、Critic、オプティマイザ、リプレイを引き継ぐ。時刻入力 `(T − t)/100` と安全ラベルを判定する最終時刻には、その軌道の段階の `T` を使う。

## 数値ソルバーの失敗

平衡点計算の不収束、積分ソルバーの失敗、指定時刻への未到達、非有限の積分結果を検出すると、その試行の軌道を破棄する。同じ軌道IDと段階に対し、発電機機械入力・基準モータ比率・物理パラメータの誤差を別の乱数系列で抽選し、初期化から再試行する。既定の上限は20回の再試行で、使い切った場合は対象の軌道IDを示して終了する。

## 実行と出力

リポジトリのルートで実行する。

```bash
python -B case4/train_actions.py \
  --settings action_settings_main01.json --seed 11 --episodes 1000000 \
  --workers 36 --log-dir case4/logs/horizon_1000k
```

`--stage-percentages 10 15 20` のように、最初の3段階の比率を起動時に指定できる。3つの合計は100未満とし、第4段階に残りを割り当てる。終了時刻と累積エピソード数を直接指定するには `--stages 100:150000 200:300000 300:450000 390:1000000` を使う。`--solver-max-retries` で再試行の上限を変更できる。

## 行動を環境に適用しない比較

`--no-apply-actions` を指定すると、Actorや探索による選択行動をリプレイに記録してTD3で更新し、Julia環境には毎ステップ0を渡す。`metrics.csv` の `initial_action` は初回の選択値、`initial_applied_action` は環境への初回の入力値。

```bash
python -B case4/train_actions.py \
  --settings action_settings_main01.json --seed 11 --episodes 1000000 \
  --workers 36 --stage-percentages 15 15 15 --no-apply-actions \
  --log-dir case4/logs/horizon_no_apply_1000k
```

各実行の時刻名フォルダに `config.json`、`metrics.csv`、`learning.csv`、`tensorboard/`、ActorとCriticの `agent-*` を保存する。`metrics.csv` には段階の終了時刻、軌道の実際の終了時刻、ソルバー再試行回数が入る。

## Criticの更新頻度を半分にする比較

[遷移10件ごとに更新した200万エピソード版](logs/horizon_no_apply_40_20_20_20_step10_2000k/1128_122002/config.json)を比較元とし、`--critic-update-interval-steps 20` で遷移20件につき1回に変更する。初期重みから学習し、段階配分は40 / 20 / 20 / 20%、環境への操作量は0とする。ActorはCriticの4更新につき1回更新する。

```bash
python -B case4/train_actions.py \
  --settings action_settings_main01.json --seed 11 --episodes 2000000 --workers 36 \
  --stage-percentages 40 20 20 --no-apply-actions --critic-update-interval-steps 20 \
  --log-dir case4/logs/horizon_no_apply_40_20_20_20_step20_2000k
```

## 減らした更新頻度で200万から300万エピソードまで追加学習

200万エピソードで保存したActor・Critic、ターゲットネットワーク、オプティマイザ、更新回数を復元する。追加の100万エピソードは最終段階の終了時刻390秒で学習する。環境への操作量は0とし、Criticは遷移20件につき1回更新する。再開後の軌道でリプレイを再構築し、2,000遷移がたまった後に更新を再開する。

```bash
python -B case4/train_actions.py \
  --settings action_settings_main01.json --seed 11 --episodes 3000000 --workers 36 \
  --stages 390:3000000 --no-apply-actions --critic-update-interval-steps 20 \
  --resume-checkpoint case4/logs/horizon_no_apply_40_20_20_20_step20_2000k/1204_195818/agent-2000000 \
  --log-dir case4/logs/horizon_no_apply_step20_resume2000k_to3000k
```

2026年12月6日04:00（日本時間）から、遷移20件ごとに更新したCase 6の完了ログと最終チェックポイントを確認する。未完了なら15分おきに再確認し、Case 4の追加学習を開始した時点で確認を終了する。出力先は `case4/logs/horizon_no_apply_step20_resume2000k_to3000k/<実行時刻>/`。

## GPU学習器による200万エピソードの比較

[CPU学習器での200万エピソード実行](logs/horizon_no_apply_40_20_20_20_step10_2000k/1128_122002/config.json)の設定を読み込み、初期重みから学習する。終了時刻100・200・300・390秒の配分は40・20・20・20%。seed 11、JuliaのCPUワーカー36、環境への補正行動0、Criticは10遷移につき1回、ActorはCriticの4更新につき1回。中央の学習器をCUDAで動かし、GPUへのテンサー割当と同期に成功してから学習を開始する。

GPUが利用できるホストの端末で実行する。

```bash
systemd-run --user --unit=renew-pes-case4-gpu-step10-2000k \
  --working-directory=$PWD \
  python -u -B case4/run_gpu_2000k.py
```

標準出力は `journalctl --user -u renew-pes-case4-gpu-step10-2000k -f` で確認できる。`case4/logs/horizon_no_apply_40_20_20_20_step10_2000k_gpu/<実行時刻>/` に設定、CUDAデバイス情報、TensorBoardログ、10万エピソードごとのチェックポイントを保存する。学習の起動と更新には現行の共通ランナーを使用する。CPU実行時のソースと比較すると、一部の共通スクリプトのSHA-256に差がある。比較には各実行の `params.txt` も参照する。
