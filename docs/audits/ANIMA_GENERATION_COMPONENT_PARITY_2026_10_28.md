# Anima Generate / training sample 経路監査 — 2026-10-28

## 結論

Generateの外部Qwen3探索と欠損検証に不具合があった。training checkpointの
隣にTEがない場合、旧`_find_first`は任意のsafetensorsを返し、DiT checkpoint
自身がQwen3として選ばれる。`load_qwen3_text_encoder`は`strict=False`の欠損を
表示するだけで、初期化されたままのQwen3を返していた。

run185のtraining loadは`companion_path`を元モデルへ向けるため、正しい
`qwen_3_06b_base.safetensors`を使う。旧Generateのsource/settingsで探索を再現すると
checkpoint自身が選ばれ、正しいQwen3のparameter keyとの一致は0件だった。
これはsource/ヘッダーと同じloader引数による再現であり、サーバープロセスの
メモリーを直接読み出した証拠ではない。主な検証要約はJSON（非公開証跡）。

Qwen3がないこと自体は保存ミスではない。run185は`train_text_encoder=false`で、
`component.te.embedded=0`。checkpointにはDiT、LLMAdapter、U-Net/CNNとVAEがある。
外部TEの誤解決を、学習済みCNNや重み全体の破損と混同しない。

## 処理別の照合

| 段階 | training sampleとGenerateの確認結果 |
|---|---|
| 保存・復元 | run185の1139 tensorsは全てF32。`net.*`945、VAE194。942 named optimizer状態は今回読み込まず、学習を再開していない |
| 外部TE | trainingはbaseのsplit layout、旧Generateは隣接DiTを誤選択。ここが実証された不整合 |
| tokens / masks | 正しい同一TE・prompt条件で、positive/negativeのQwen/T5入力・maskが一致 |
| TE出力 | 正しい共有部品状態で、positive/negative embeddingsがbitwise一致 |
| LLMAdapter / DiT | FP32保存重み＋BF16 autocast。hybrid topologyは保存specを復元。最初のcond/uncond予測がbitwise一致 |
| scheduler / CFG | 同じ共通sampler。Euler、shift3、seed、解像度、steps、CFGを合わせると最終latentが一致 |
| caches / fusion | 主比較はSpectrum/FBCache/KV cache/CFG batch/fusion/reuseを無効化。元request比較では元設定を保持 |
| VAE | 同じVAEを使う比較ではPNG一致。historical training loadのVAE FP32とGenerate BF16は別の精度差として残し、全面bitwise同値とは主張しない |
| 非永続RoPE | loader dtypeによるLLMAdapter `inv_freq`のF32/BF16差は残る。共有状態の経路比較と、過去のtraining loadの再現は区別する |
| 後処理 | 色ムラ除去0/100は同seedで輪郭・構図を変えず、色に差を生む。samplingの解消策にはしない |

共通samplerのautocast修正は[前段監査](ANIMA_GENERATION_AUTOCAST_2026_10_28.md)、
Spectrumの数値修正は[別監査](SPECTRUM_AUTOCAST_PRECISION_2026_10_28.md)に記載。
共通loaderのFP16引数はAnima safetensors分岐でBF16へ上書きされるため、
「GenerateのTEがFP16」という調査途中の仮説は棄却した。

## 修正仕様・所有関係

- Animaのヘッダー検査は`discovery.py`に置き、UIのComponents互換性検査と
  自動探索が共有する。既存の`anima_loader`からのimportは再exportで維持する。
  名前一致でもDiTや壊れたヘッダーはTEとして受け入れない。正しい独自名のTE、
  native/diffusers両レイアウトのQwen VAEはヘッダーで判定する。
- 従来のexplicit / split layout / local store / compatible siblingを優先し、
  TEが未解決の場合だけ登録済みモデルrootを浅く探索する。root取得は共通の
  `models/common/model_root.py`に置き、Anima固有のフォルダー名・TE形状の判断は
  Anima側に残す。固定ドライブや再帰的な全ドライブ探索はない。
- 複数の互換TEが見つかれば、勝手に1つ選ばず明示選択を要求する。explicitの
  選択は維持するが、load時の妥当性・完全性検証は省略しない。
- Qwen3-0.6Bの単体ファイル・HF directoryの双方で必要weight欠損を拒否する。
  HF directoryはローカルのみで読む。単体ファイルからの構築もevalへ揃える。
  意図的に使わないdirectoryの`lm_head.weight`欠損はencoder欠損として扱わない。

APIのパラメータ・既定値・公開DTOの変更はない。frontend側の既存Components
選択とエラー経路をsourceで確認し、Components回帰を含めた。新しいブラウザー
目視受入やfrontend buildを行ったとは主張しない。

## 実GPU比較と残る症状

同じrun185 checkpointで、正しいTEによる1472×896/40steps/CFG3.5/shift3の実生成を
実行。さらに512×512/8stepsでGenerateと実際のtraining sample関数を、共有部品状態
で比較し、tokens/masks、embeddings、最初のcond/uncond予測、最終latent、PNGが全て一致。
optimizerを持つ本番trainerやデータセットの初期化は不要で、run185はstopped139399を維持。

文字・ゲームUI風の崩れが多かった元50steps requestは、同seed・prompt・設定で
正しいTEを使うと整った人物画像になり、前の多数の文字/UI風の崩れは見られなかった。
これは限定された実例の目視で、全promptや品質全体の合格ではない。

紫髪の元signed promptは正しいTEでも黒い画像となり、signed Vの操作だけ外すと
黒背景に小さい顔が残った。通常のpositive/negativeに書き換えても小さい顔が残る。
この通常promptをtraining sample関数とGenerateの両方で、832×1152/20steps/CFG7、
同じflash・fusion OFF・後処理0に揃えると、最終latent/PNGがbitwise一致し同じ小さい顔
が得られた。したがってTE修正後のこの残存条件をGenerate固有のバグと断定しない。
trainingの標準sample promptと異なる条件でのモデル応答・negative/CFG等の影響は別問題。

最初の紫髪の経路比較はprobeの初期attentionがnative、Generateがflashで、fusionも
不一致だったため同値assertionに失敗した。履歴を保持し、設定を揃えたfresh retryで
上記の一致を確認した。許容差拡大や失敗結果の上書きはしていない。

## CPU・検証境界・保持

最終重点68件成功。広域は185成功＋3 subtests、12失敗でexit1。12件は変更していない
mainでも同じ`anima_spatial_boundaries`のlegacy/auto fresh-swap fixtureで再現した。
新規の失敗として隠さず、全件成功とは報告しない。compileとAPIの実importは成功し、
CPU検証でCUDAは未初期化。ヘッダーの最終2ガードはGPUのtensor処理を変更せず、CPUで検証。

隔離調査フェーズではrun185のstart、stop、backend restart、main変更は行わず、model選択を保持した。
GPUプロセス終了まで確認する。allocatorのプロセス内残量は約9MiB、reserved約22MiBで、
モデル自体のGPU保持は終了。0と記録しない。

実生成例、latent、prompt本文、生ログ、端末固有パスはコミットしない。これらは
main checkoutのignored `local/anima-generation-output-parity/`と既存galleryに保持し、
新規checkpointのコピーは作っていない。実データセット画像は開いていない。


## 承認後のmain統合・本番公開

ユーザー承認に基づき、TE修正`fdae3607161d08c81057ebc6812960b2b0965279`を
最新mainへ競合なしのff-onlyで統合した。main上でも変更モジュールのcompileと
APIの実importを行い、CUDA未初期化で成功した。

専用`POST /api/v1/system/restart-backend`を1回実行し、再起動前と異なる
listener PID・起動時刻で新backendへの置換を確認した。実サーバーのロードログで
`qwen_3_06b_base.safetensors`の選択と`Qwen3 load: missing=0, unexpected=0`を
確認し、モデルのロード完了を確認した。隔離probeの結果だけで本番ロードを代用していない。

checkpointは同じ`step_139399.safetensors`、VAEは同じembedded bundleを維持。
保存済み生成設定、生成・学習default、run185 params/sample、元YAML、モデル復元設定、
登録directory設定、ownerのpackage hashは再起動前後で一致した。
run185はstopped139399を維持し、startは送信していない。

この公開確認では新たな生成を行っていない。実生成例・prompt本文・生ログ・端末固有パスは
引き続きignored localだけに保持し、この追記も監査文書とsanitized JSONのみをコミットする。
前段の限定的な品質証拠と、残るprompt条件・精度差の境界は変更しない。
