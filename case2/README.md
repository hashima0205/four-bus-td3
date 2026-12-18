# Case 2　LTC操作を学習するTD3

[Case 1](../case1/README.md) と同じJuliaモデルで、Actorが1秒ごとにLTCの電圧目標を操作する。事前計算10秒の直後に線路リアクタンス `X14` を2倍にし、発電機角度が10 rad以上、モータすべりが1以上、または時刻390秒で終了する。発電機角度とモータすべりの終端安全ラベルを個別に記録する。

## 操作と更新

- [Main01の操作設定](../action_settings_main01.json) を使用する。電圧目標は1.0 p.u.から始まり、各ステップで `action / 10` を加え、0.9〜1.1 p.u.に収める。
- 最初の2,000遷移は `[0, 1)` の一様乱数で操作する。その後はActorの出力に標準偏差0.1の正規ノイズを加え、`[-1, 1]` に収める。
- Criticは1ステップTD3の教師値を使う。途中の教師値は次状態のターゲットCriticの推定値、終端の教師値は実測ラベル。ターゲット方策のノイズは標準偏差0.2、クリップ幅0.5。20万件の遷移バッファから64件を一様抽出する。
- Criticは2,000遷移がたまった後に5エピソードごとに更新する。ActorはCriticの4更新ごとに、角度とすべりの推定安全確率の低い方を高めるように更新する。

## 実行と結果

リポジトリのルートで実行する。

```bash
python -B case2/train_actions.py \
  --settings action_settings_main01.json --seed 11 --episodes 3000000 \
  --workers 36 --log-dir case2/logs/main01_3000k
```

実行ごとに時刻名のフォルダを作成する。`metrics.csv` に実測ラベル・操作量、`learning.csv` に初期点Q値とCritic損失、`tensorboard/` に各エピソードの記録と重みを保存する。`agent-*` にはActorとCriticのチェックポイントが入る。

- [300万エピソードの実行条件](logs/main01_3000k/1126_201139/config.json)
- [最終チェックポイント](logs/main01_3000k/1126_201139/agent-3000000)
- [初期点の推定安全確率のヒートマップ](logs/main01_3000k/1126_201139/evaluation/case2_actor_initial_safety_heatmap_3000000.png)
