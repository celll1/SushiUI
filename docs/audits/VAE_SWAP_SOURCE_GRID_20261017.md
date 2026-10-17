# Source-grid swapとU-net出力保持の実装確認

2026-10-17。[実装契約](../guides/VAE_SWAP_SOURCE_GRID.md)の検証記録。
既存のAnima親token方式の画像比較とは別の、汎用port・保存形式・初期化の確認である。

## 既定値と範囲

新規swapは`vae_swap_token_policy: preserve_nd`、追加local refinerは`off`。
対応済みの画像13・動画2・音声1のswap経路に接続した。
YuE2のplannerと生成専用Music3には学習codec swapを追加していない。
媒体、normalization、frame clock等の既存の互換性検査は維持する。

可逆な空間・時間の並べ替えで、元の実効token間隔とhidden Dを保つ。
潜在値は切り捨てず、必要な空き座標だけclean zeroで埋める。
空間v3は、校正したsource経路に全target channelの経路を追加する。
新しい入力列は小さな非ゼロ値、出力行はゼロで初期化する。
元codecにない情報も入力できるが、任意codecに対するbody全体のfull-rank性は保証しない。

同じ物理canvasが両codec・patch・位相・topologyの整列条件を満たす必要がある。
現portではexposed scaleが正の整数でないpatch選択は明示的に拒否する。
校正canvasは共有格子へ整列し、分割入力も位相単位にそろえる。
元VAEでの生成画像と新VAEでの未学習生成画像の一致は、この幾何契約の保証に含まない。

## U-netの初期出力

新規pooled presetは`preserve_output: gated_teacher_v1`を持つ。
同じswap済みflatモデルのnative block区間を、同じnoisy stateと条件で再実行し、
ゼロ初期化gateでpooled側へ移行できるようにした。教師clean画像を入力する経路ではない。
text/reference prefix、LTXの更新されるaudio stream、nested region、dropout RNGも扱う。

汎用方式の初期費用は**native経路＋pooled経路**である。
gateの学習だけでcoarse-onlyの画質や計算削減が保証されるわけではない。
`retire_teacher`はcoarse出力を受け入れる明示操作で、保存したflagによりnative再実行を省く。
この保存modeの学習はBlock Swapを無効にする。compressed-skip再実行も併用を拒否する。
互換v2 Animaには、検証済みの親token・nearest delta・親RoPEの最適化経路を残す。

## 検証

重点テストは**156 passed**。対象は可逆grid、API→YAML、画像・pixel base・動画・音声の
校正と実行、出力保持、13 pooled portのnative forward、分割生成、checkpoint、refiner removal。
Mingでは通常・分割weightファイルにgateとboolean flagを保存・復元した。
Ming global adapter付きFull FTは新source-gridで2 updateし、codecとbundleの再読込も確認した。
Chimeraは旧方式とsource-grid双方で、5 prediction contract・RGB/RGBAの保存と生成を確認した。

広い回帰実行は**1837 passed、44 skipped、107 subtests passed、1 failed**。
失敗は変更していない`vae_and_tagger_nothing_trained_test.py`の
`test_tagger_writes_no_model_checkpoint_while_the_census_is_zero`。
Tagger ASTのcheckpoint呼出し配置について`exempt == 6`を要求し、実際は0となる。
検査対象`backend/core/tagger/tagger_trainer.py`と当該テストは本変更で編集していない。
CUDA用ケースはCPU回帰から分離した。

変更Python **125ファイルのpy_compile、91実装moduleの実import**を確認した。
importおよびCPUテスト終了時にCUDAは未初期化だった。
実schema routerのASGI応答はHTTP 200で、`preserve_nd`と`off`を返した。
OpenAPIのdefault/enumも一致する。frontendは型・送信経路・既定値・disabled状態・
非同期検証・エラー表示を静的確認した。build/type-checkはowner実行のため未実施。

### 小型nativeモデルのGPU確認

RTX 6000 Ada、勾配checkpointingあり。各caseでFull SGD 1 updateとstate復元を行った。

| Architecture | dtype | N / D | 初期最大出力差 | 更新後の保存復元MSE |
|---|---|---|---:|---:|
| Anima | FP32 | 384 / 48 | 0 | 0 |
| Anima | BF16 | 384 / 48 | 0 | 0 |
| Flux2 | FP32 | 384 / 32 | 0 | 0 |
| Flux2 | BF16 | 384 / 32 | 0 | 0 |

gateと本体のgradientは有限だった。teacher退役後はAnimaが384→96→384、
Flux2 single streamがtext prefixを含め389→101→389で実行され、native再実行はなかった。
小型modelの数値確認であり、全公式weight・全codec組合せの画質や収束の受入ではない。
再実行用scriptは`examples/vae_nd_preservation_smoke.py --execute --output <path>`。
詳細ログはローカルの`outputs/audits/vae_nd_preservation_20261017/`に保存した。

run 184のcheckpoint・設定は変更せず、長時間runも再開していない。
稼働backendは再起動していないため、新しい既定値の反映は次回起動時となる。
