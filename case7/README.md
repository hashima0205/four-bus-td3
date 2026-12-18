# Case 7　ホライゾン配分を見直した120万エピソード学習

[Case 4の200万エピソード実行](../case4/logs/horizon_no_apply_40_20_20_20_step10_2000k/1128_122002/config.json)を比較元に、総エピソード数を200万から120万に、段階配分を40・20・20・20%から10・25・35・30%に変更する。機械入力420〜450 MW・基準モーター比率0〜0.10の領域で、モーターすべりの安全確率の推定値 `Q1` を少ないエピソードで再現できるかを調べる。

| 段階 | 終了時刻 | 事前計算後の最大ステップ数 | 割合 | エピソード数 | 累計 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1 | 100秒 | 90 | 10% | 120,000 | 120,000 |
| 2 | 200秒 | 190 | 25% | 300,000 | 420,000 |
| 3 | 300秒 | 290 | 35% | 420,000 | 840,000 |
| 4 | 390秒 | 380 | 30% | 360,000 | 1,200,000 |

- 初期重みから開始し、seedは11、ワーカーは36。事前計算は10秒、`dt = 1秒`。時刻入力は段階の終了時刻 `T` に対する `(T - t) / 100`。
- [Main01の設定](../action_settings_main01.json)で選んだ行動をリプレイに記録し、環境には毎ステップ0を渡す。
- 1ステップTD3の教師値は双子のターゲットCriticの平均を使う。ウォームアップ2,000遷移後、環境の10ステップごとにCriticを1回、Criticの4更新ごとにActorを1回更新する。ミニバッチは64件。
- 各段階の完了時にモデル、オプティマイザ、リプレイを引き継ぐ。ソルバーの不収束時は初期条件を再抽選し、最大20回再試行する。

Case 4と比較する際は、同じ事前計算10秒後の初期状態、評価終了390秒、Criticへの行動入力0で `Q1` を計算する。注目領域の平均・最小値・格子点ごとの差を確認する。

## 実行と保存先

作業ディレクトリのルートで実行する。

```bash
python -u -B case7/train_actions.py \
  --settings action_settings_main01.json --seed 11 --episodes 1200000 \
  --workers 36 --stage-percentages 10 25 35 --critic-update-interval-steps 10 \
  --save-freq 20000 --log-dir case7/logs/horizon_no_apply_10_25_35_30_step10_1200k
```

`case7/logs/horizon_no_apply_10_25_35_30_step10_1200k/<実行時刻>/` に `config.json`、`metrics.csv`、`learning.csv`、`simulation_parameters.csv`、`tensorboard/` とチェックポイント `agent-*` を保存する。`learning.csv` とTensorBoardに毎エピソードの報酬と初期Q値を記録する。重みを2万エピソードごとに保存し、各段階の終了時点と10万エピソード刻みの重みを参照できるようにする。systemdユーザーサービスの標準出力は実行時刻フォルダの親にある `training.log` に保存する。

## 終了時刻450秒で30万エピソードを追加学習

120万エピソード時点の `agent-1200000` からActor・Critic、ターゲットネットワーク、オプティマイザ、更新回数を復元する。エピソード1,200,001〜1,500,000は終了時刻450秒で学習する。事前計算10秒後の残り時間は440秒で、`dt = 1秒` のため最大440ステップ。36ワーカー、seed 11、環境への行動入力0、Critic更新間隔10ステップを使う。リプレイは追加学習の軌道で再構築し、2,000遷移がたまってから更新を再開する。

```bash
python -u -B case7/train_actions.py \
  --settings action_settings_main01.json --seed 11 --episodes 1500000 \
  --workers 36 --stages 450:1500000 --critic-update-interval-steps 10 \
  --resume-checkpoint case7/logs/horizon_no_apply_10_25_35_30_step10_1200k/1209_020958/agent-1200000 \
  --save-freq 20000 --log-dir case7/logs/horizon_fixed450_no_apply_step10_resume1200k_to1500k
```

追加学習の出力は `case7/logs/horizon_fixed450_no_apply_step10_resume1200k_to1500k/<実行時刻>/` に保存する。最終チェックポイントは `agent-1500000`。systemdユーザーサービスの標準出力は実行時刻フォルダの親にある `training.log` に保存する。
