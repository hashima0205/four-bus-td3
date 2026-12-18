# 4母線系統の不安定化リスク推定

誘導電動機を含む系統の時系列計算、TD3学習、独立モンテカルロ評価と修論4.4.1・4.4.2の作図に使ったコード。Linuxでリポジトリ直下から実行する。共有用に実験機固有のパスと作図の入力先を変更した。元のログ、モデル、試行別DBは含めていない。

## 保存済みの評価データから作図

Python 3.13.9と日本語フォント TakaoPGothic（Ubuntuの fonts-takao-gothic）を使用。作図だけならJulia・GPUは不要。

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install numpy==2.3.4 pandas==2.3.3 matplotlib==3.10.6 pillow==12.0.0
python plot_thesis.py
python thesis_4_4_2/4bus_learning/revision_gpu/code/check.py
```

出力の基点は thesis_4_4_2/4bus_learning 。revision_gpu/figures に学習過程・MAE・モンテカルロ・補正行動比較、compensation/figures に補正行動ありの図、revision_gpu/tables に比較表を出力する。revision_gpu/data が採用したGPU版。revision_fixed_uninterrupted/data のスケジューリングは旧CPU版。各手法の履歴確認用スクリプトには別途、実験当時のログと検証データが必要なものがある。

## 学習環境

Julia 1.11.9 の実行ファイルを PATH に設定する。JuliaCall用と系統モデル用に2つの環境を同梱した。GPU版はCUDA対応PyTorch 2.9.0（実験時cu128）と対応ドライバを使用。

```bash
python -m pip install -r requirements.txt
julia --project=juliacall_env -e 'using Pkg; Pkg.instantiate()'
julia --project=julia_env -e 'using Pkg; Pkg.instantiate()'
python case4/run_gpu_2000k.py --print-config
python case4/run_gpu_2000k.py
```

最後のコマンドは200万エピソードの新規学習を開始する。設定表示のみならその直前まで実行する。出力は case4/logs 以下。各ケースの起動例は case1～case10 の README、採用実行の設定は configs を参照。過去の実行IDを含む再開・再評価コードでは、実際のログ保存先とチェックポイントを指定し直す。トレーニングは非同期で進み、同じseedでも結果が変わり得る。

|手法|実行ID|エピソード数|
|---|---|---:|
|固定 Case 6|1207_113412|2,000,000|
|段階的 Case 4 GPU|1215_104754 → 1216_125620|2,000,000|
|細分化 Case 10|1214_122344|500,000|
|ランダム化 Case 9|1211_125708|500,000|
|補正行動あり Case 5|1129_172005|2,000,000|

Case 4は190万回で保存したモデルから10万回を追加した。重複分と停止時間を除いた学習時間は21.674時間。再開時にリプレイを再構築した。上記の学習では教師値に双子ターゲットCriticの平均を用い、作図では要因別にオンラインCriticの最小値を使用した。

## 実装の所在

- VoltageStabilityExample.jl が系統モデル、agent/ が方策・価値関数、main_training_TD3_async.py が非同期学習を担当する。
- 評価は51×51格子、単回線開放10秒、終了390秒、残り380秒。方法Aでは基準初期観測にノイズを追加せず、補正行動なしでは行動0、ありでは決定論的Actor出力を使用する。
- 独立モンテカルロは各格子200試行。補正なしは thesis_4_4_2/4bus_learning/code/run_independent_mc.py、補正ありは case5/actor_mc/ の prepare.py と run.py を使用した。prepare.py はCase 5の重みからJulia用コードを生成し、同ディレクトリの実行コードも再生成する。再シミュレーションには対応する重みが必要。
- plot_thesis.py は集計済みのCSV・NPZを使用する。修論用に採用した実行の図を再生成するための入口で、新規学習の出力を自動で採用する機能はない。
