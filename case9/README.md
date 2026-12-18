# Case 9　クリップした正規分布でホライゾンを抽選する学習

[Case 8](../case8/README.md) を比較元に、各エピソードの終了時刻を平均390秒・標準偏差100秒の正規分布から抽選し、11〜400秒にクリップする。11秒未満の抽選値は11秒、400秒より大きい抽選値は400秒を使う。正規分布の上側の約46.0%が400秒に集まる。初期重みから50万エピソードで、390秒評価の安全確率を比較する。

- seed 11、36ワーカー、事前計算10秒、通常のステップ幅1秒。終了時刻は秒未満も保持し、最終ステップを短縮して指定時刻で終了する。NNの時刻入力は `(T - t) / 100`。
- Case 8と同じ1ステップTD3、ミニバッチ64件、リプレイ容量20万遷移。ウォームアップ2,000遷移後、10ステップごとにCriticを1回、Criticの4更新ごとにActorを1回更新する。
- [Main01](../action_settings_main01.json) の行動をリプレイに記録し、環境への入力は0。ソルバーの不収束時は、抽選済みの終了時刻を使い、初期条件を再抽選して最大20回再試行する。
- 終了時刻の乱数は軌道IDの順に生成する。初期条件や探索には別の乱数系列を使う。

## 実行と保存先

作業ディレクトリのルートで実行する。

```bash
python -u -B case9/train_actions.py \
  --settings action_settings_main01.json --seed 11 --episodes 500000 --workers 36 \
  --horizon-normal 390 100 11 400 --critic-update-interval-steps 10 --save-freq 50000 \
  --log-dir case9/logs/horizon_normal390_sd100_clip11_400_step10_500k
```

`case9/logs/horizon_normal390_sd100_clip11_400_step10_500k/<実行時刻>/` に設定、学習ログとチェックポイントを保存する。`metrics.csv` の `horizon_end_s` はクリップ後の目標時刻、`end_time_s` は実際の終了時刻。報酬と初期Q値は毎エピソード、重みは5万エピソードごとに保存する。TensorBoardは実行時刻フォルダ内の `tensorboard/`、サービスの標準出力は親フォルダの `training.log` に保存する。

Case 8とのヒートマップ比較では、評価の終了時刻を390秒に指定する。
