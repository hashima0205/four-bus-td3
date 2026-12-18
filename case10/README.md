# Case 10　学習の進行に合わせてホライゾンを延ばす学習

[Case 9](../case9/README.md) を比較元に、各軌道の終了時刻を進捗の割合で決める。軌道番号 `e` は1から数え、終了時刻は秒単位で `T = max(11, (400 * e) // 500000)` とする。整数除算は小数部分の切り捨てに相当する。Juliaへ軌道を割り当てる際に `T` を確定し、並列ワーカーで軌道の終了順が入れ替わっても、同じ軌道番号には同じ `T` を割り当てる。

| 軌道番号 | 終了時刻 |
| ---: | ---: |
| 1〜14,999 | 11秒 |
| 15,000 | 12秒 |
| 50,000 | 40秒 |
| 100,000 | 80秒 |
| 250,000 | 200秒 |
| 487,500 | 390秒 |
| 500,000 | 400秒 |

- 初期重みから50万エピソード。seed 11、36ワーカー、事前計算10秒、ステップ幅1秒。終了時刻11秒の軌道は事前計算後に1ステップ。NNの時刻入力は `(T - t) / 100`。
- Case 9と同じ1ステップTD3。ミニバッチ64件、リプレイ容量20万遷移、ウォームアップ2,000遷移。環境の10ステップごとにCriticを1回、Criticの4更新ごとにActorを1回更新する。
- [Main01](../action_settings_main01.json) の行動をリプレイに記録し、環境への入力は0。ソルバーの不収束時は同じ終了時刻で初期条件を再抽選し、最大20回再試行する。

## 実行と保存先

作業ディレクトリのルートで実行する。

```bash
python -u -B case10/train_actions.py \
  --settings action_settings_main01.json --seed 11 --episodes 500000 --workers 36 \
  --horizon-linear 11 400 --critic-update-interval-steps 10 --save-freq 50000 \
  --log-dir case10/logs/horizon_linear11_400_step10_500k
```

出力先は `case10/logs/horizon_linear11_400_step10_500k/<実行時刻>/`。`config.json` に上下限と総エピソード数を記録する。`metrics.csv` の `rollout_id` は終了時刻の計算に使う軌道番号、`horizon_end_s` は計算した終了時刻、`end_time_s` は実際の終了時刻。報酬と初期Q値は毎エピソード、重みは5万エピソードごとに保存する。TensorBoardは実行時刻フォルダ内の `tensorboard/`、サービスの標準出力は親フォルダの `training.log` に保存する。
