# Case 6　固定ホライゾンでの比較

ホライゾンを段階的に延ばす効果を調べる。[Case 4の200万エピソード実行](../case4/logs/horizon_no_apply_40_20_20_20_step10_2000k/1128_122002/config.json)では終了時刻を100、200、300、390秒とした。Case 6では全エピソードで終了時刻を390秒とし、同じ初期重みのseedと学習設定を使う。

| 項目 | 設定 |
| --- | --- |
| 学習規模 | 初期重みから200万エピソード、seed 11、36ワーカー |
| 時間条件 | 事前計算10秒、`dt = 1秒`、事前計算後は最大380ステップ。時刻入力は `(390 − t) / 100` |
| 初期条件 | `Pm` 300〜450 MW、基準モーター比率0〜0.4。Case 4と同じ物理パラメータの摂動を適用 |
| 行動 | [Main01](../action_settings_main01.json)で選んだ `ΔV3o` をリプレイに記録し、環境には各ステップで0を渡す |
| 学習方式 | 1ステップTD3。双子のターゲットCriticの平均を教師値に使用。`γ = 1.0`、`τ = 0.005` |
| 更新・学習率 | ウォームアップ後、環境の遷移10件につきCriticを1回、Criticの4更新につきActorを1回更新。学習率はCritic `1e-4`、Actor `1e-5` |
| リプレイ | 容量20万遷移、ウォームアップ2,000遷移、ミニバッチ64件 |
| 報酬・終了 | 発電機角度とモーターすべりの安全ラベルを終端で個別に付与。いずれかの危険閾値に達するか390秒に達した時点で終了 |
| ソルバー失敗 | 初期条件を再抽選して最大20回再試行 |

両ケースのチェックポイントを同じ初期状態と終了時刻390秒で評価する。200万エピソード時点に加え、累積Critic更新回数が近いチェックポイントでもQ値を比較する。

## 実行と保存先

リポジトリのルートで実行する。

```bash
python -B case6/train_actions.py \
  --settings action_settings_main01.json --seed 11 --episodes 2000000 \
  --workers 36 --log-dir case6/logs/horizon_fixed390_no_apply_step10_2000k
```

`case6/logs/horizon_fixed390_no_apply_step10_2000k/<実行時刻>/` に `config.json`、`params.txt`、`metrics.csv`、`learning.csv`、`simulation_parameters.csv`、`tensorboard/` を保存する。報酬と初期Q値は各エピソード、Actor・Criticの重みは10万エピソードごとに記録する。チェックポイントは `agent-*`。`metrics.csv` の `initial_action` は選んだ行動、`initial_applied_action` は環境へ渡した0を示す。

## 80万エピソード時点からの再開

`--resume-checkpoint` はActor・Critic、ターゲットネットワーク、オプティマイザ、更新回数を復元する。`--episodes` は再開後の累計目標を指定する。リプレイは再開後の軌道で作り直し、2,000遷移がたまってから再び更新を始める。行動選択には再開直後から復元したActorと探索ノイズを使う。

```bash
python -B case6/train_actions.py \
  --settings action_settings_main01.json --seed 11 --episodes 2000000 --workers 36 \
  --resume-checkpoint case6/logs/horizon_fixed390_no_apply_step10_2000k/1201_211202/agent-800000 \
  --log-dir case6/logs/horizon_fixed390_no_apply_step10_2000k_resume800k
```

学習ログを結合するときは、元の実行の1〜800,000と、再開後の800,001以降を使う。

## Criticの更新頻度を半分にする比較

固定ホライゾン390秒で、`--critic-update-interval-steps 20` を指定して遷移20件につきCriticを1回更新する。初期重みから200万エピソードを学習し、環境への操作量は0とする。ActorはCriticの4更新ごとに更新する。

```bash
python -B case6/train_actions.py \
  --settings action_settings_main01.json --seed 11 --episodes 2000000 --workers 36 \
  --critic-update-interval-steps 20 --log-dir case6/logs/horizon_fixed390_no_apply_step20_2000k
```

2026年12月5日08:45（日本時間）から、同じ更新頻度で学習したCase 4の完了ログと `agent-2000000` を確認する。片方でもそろっていなければ15分後に再確認し、両方がそろったらCase 6を起動して確認を終了する。
