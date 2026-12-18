# Case 8　ホライゾンを抽選する100万エピソード学習

[Case 7](../case7/README.md) を比較元に、段階ごとに固定していた終了時刻を、エピソードごとに抽選する方式へ変更する。390秒近傍をよく学習しながら短いホライゾンも混ぜ、390秒で評価したときの発電機角度とモーターすべりの推定を比較する。

[採用確率表](../horizon_distributions/horizon_distribution_le300_20pct_peak389.csv) の50〜399秒を1秒刻みで使用する。300秒以下20%、380秒以下40%、385〜395秒50%、390〜399秒10%。区間は重複する。389秒が11.6%、390秒ちょうどが4.5%。抽選回数の比率は確率表の比率の近くで変動する。

- 初期重みから100万エピソード、seed 11、36ワーカー。事前計算10秒、`dt = 1秒`。NNの時刻入力は各軌道の終了時刻 `T` に対する `(T - t) / 100`。
- Case 7と同じ1ステップTD3、ミニバッチ64件、リプレイ容量20万遷移。ウォームアップ2,000遷移後、環境の10ステップごとにCriticを1回、Criticの4更新ごとにActorを1回更新する。
- [Main01の設定](../action_settings_main01.json)で選んだ行動をリプレイに記録し、環境には毎ステップ0を渡す。ソルバーの不収束時は同じ終了時刻で初期条件を再抽選し、最大20回再試行する。
- ホライゾンの乱数は軌道IDの順に生成し、初期条件や探索の乱数とは別に管理する。

## 実行と保存先

作業ディレクトリのルートで実行する。

```bash
python -u -B case8/train_actions.py \
  --settings action_settings_main01.json --seed 11 --episodes 1000000 --workers 36 \
  --horizon-distribution horizon_distributions/horizon_distribution_le300_20pct_peak389.csv \
  --critic-update-interval-steps 10 --save-freq 100000 \
  --log-dir case8/logs/horizon_sampled_peak389_step10_1000k
```

出力先は `case8/logs/horizon_sampled_peak389_step10_1000k/<実行時刻>/`。`config.json` に確率表の内容、`metrics.csv` の `horizon_end_s` に抽選した時刻、`end_time_s` に実際の終了時刻を保存する。`learning.csv` と `tensorboard/` の報酬・初期Q値は毎エピソード記録する。重みは10万エピソードごとに `agent-*` とTensorBoardへ保存する。サービスの標準出力は親フォルダの `training.log` に保存する。

学習時の `config.json` の `T` は分布の最大値399秒。Case 7との比較に使うヒートマップでは、評価終了時刻を390秒に指定する。
