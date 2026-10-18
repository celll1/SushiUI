# Anima parent lift：追加行列LR10倍の対照

2026-10-18。[低N／N保持の1画像学習対照](ANIMA_ONE_IMAGE_ND_CONTROL_20261018.md)に続き、
N4096の構造・初期重みを固定し、追加された`fine_input.weight`と`phase`だけのLRを
10倍にして1000更新した。前回の学習済みoverlayからの継続ではない。

**追加行列は前回より大きく育ったが、clean側の固定noise評価MSEは1.06～2.40%悪化した。**
sigma=.95では7.26%改善した。同じ1000更新では、追加行列のLR増加をclean側の
予測精度改善として採用できる結果ではない。N不足やN4096の容量限界の確定とも区別する。
学習済みの追加2行列だけをゼロにすると、sigma=.0625～.75のMSEは.27～.53%改善した。
今回の条件では、成長量の増加が有用なclean側補正へ直結していない。

教師RGB、VAE再構成、過学習生成、crop／matrix、復号可能なlatentをGitに含めない。
画像・重み・生の測定物はignoredなローカル検証領域に保持する。
[Git収録監査](ANIMA_EXPERIMENT_ARTIFACT_GIT_AUDIT_20261018.md)の条件を引き継ぐ。

## 条件と唯一のLR変更

| 項目 | 条件 |
|---|---|
| 開始元 | run184の固定129000-step、SHA256 `e142f88294db794c5e5422cbd7c12fe7f475c0cb881396b43f44810bbb7298ca` |
| 教師 | 前回と同じgeneralのteacher-C 1画像、1024角へ1回Lanczos縮小、拡大・augmentationなし |
| 構造 | Anima flat ssDiT28、native patch2＋2×2 parent lift、全block N4096／D2048 |
| VAE／拡散状態 | 凍結Qwen-Image2.1 VAE、64ch／16x、native正規化済み`[1,64,1,64,64]` |
| 学習 | 1000更新、batch1、fresh AdamW8bit、warmup200、velocity MSEのみ |
| clip | per-parameter factor8／warmup200の後にglobal norm1 |
| 精度 | FP32 master weights、BF16 DiT／学習noise、FP32評価noise／VAE／生成state／CFG／Euler、TF32 off |
| その他 | SDPA、先頭24 block checkpoint、U-Net／SDXL-like／refiner off、固定caption、CFG dropoutなし |
| 評価 | 同じ4本の固定noise、6sigma。純T2IはEuler40／shift3、2seedのCFG1＋1seedのCFG3.5 |

| group／parameter | 前回HIGH | 今回HIGH |
|---|---:|---:|
| 共通DiT／bridge | 7.5e-7 | 7.5e-7 |
| fresh IO | 7.5e-6 | 7.5e-6 |
| LLM adapter | 2e-7 | 2e-7 |
| `fine_input.weight`、`phase` | 7.5e-7 | **7.5e-6** |
| `position_mix` | 7.5e-7 | 7.5e-7 |

変更したのは139,264 parameterのLRだけで、総parameter数2,092,542,993と全shapeは
両HIGHで同じ。`position_mix`は共通base groupへ残す。位置係数の値自体は通常どおり
学習され、今回の学習過程に応じて変わるため、係数値を固定した実験という意味ではない。
低Nの前回LOW（N1024）は参考列で、今回の直接対照はHIGH同士である。

## 一致の確認

同じsourceからzero-initのliftを付けるため、LR変更は変換直後の出力を変えない。
前回HIGHと、初期の6sigma単回復元・3条件の純T2I、計9個の保存latentがbit一致した。
最初の学習lossもbit一致した。source、教師pixel／posterior、text context、評価noise、
training seed、sigma列、warmup列、clip設定を合わせる。
学習forwardへ追加する入力はなく、通常のnoisy state・時刻・text条件からvelocityを推定する。

## 1000更新後の固定noise評価

native64ch latentのvelocity MSE、同じ4本のnoiseの平均。
改善率は`(HIGH1-HIGH10)/HIGH1`。負値は今回の悪化を示す。

| sigma | 前回HIGH、追加LR1倍 | 今回HIGH、追加LR10倍 | 今回の改善率 |
|---:|---:|---:|---:|
| .0625 | .877491 | .886827 | -1.06% |
| .125 | .655915 | .664761 | -1.35% |
| .25 | .332590 | .340564 | -2.40% |
| .5 | .110801 | .113984 | -2.87% |
| .75 | .049668 | .050699 | -2.07% |
| .95 | .082544 | .076549 | +7.26% |

300更新では全6sigmaで.14～1.82%改善したが、600更新では全6sigmaで悪化した。
この予算・seedで全帯域が単調に改善する結果ではない。良かった途中時点だけを採用せず、
事前に揃えた1000更新を主比較とする。

## 追加経路の成長

| 1000更新後 | 前回HIGH | 今回HIGH |
|---|---:|---:|
| fine input weight norm | .0049069 | .0628068 |
| phase norm | .0007183 | .0087441 |
| position mix | .00004664 | .00005039 |
| lift直後の4子の差RMS、sigma=.25 | .00005415 | .00061225 |
| 最終blockの4子の差RMS、sigma=.25 | 2.15603 | 2.71547 |

fine inputのnormは約12.8倍、phaseは約12.2倍となり、学習可能な経路の成長は確認できる。
子差RMSはraw hiddenの測定であり、情報量や有効容量の比率ではない。
weightの成長だけで有用な細部情報が育ったと判断せず、出力と経路の取り外しを併せて読む。

## 純T2Iと細部

凍結VAE再構成へのPSNR／SSIM。構図・位置・色の差も含む1画像への接近度であり、
artifactだけの品質指標ではない。

| seed／CFG | 前回HIGH、追加LR1倍 | 今回HIGH、追加LR10倍 |
|---|---|---|
| 611809507／1 | 15.56dB／.6281 | 16.67dB／.6550 |
| 918273645／1 | 18.10dB／.7076 | 16.45dB／.6500 |
| 611809507／3.5 | 14.02dB／.5833 | 13.69dB／.5818 |

全体matrix、衣装ROI、既知教師denoiseを目視した。
今回も教師の構図・衣装色は覚えたが、スカート裾の刺繍・レースが粗い断片へ置き換わる
乱れが残り、前回HIGHより細部が明確によくなる所見はなかった。
sigma=.25／.5の単回復元でも、教師／VAE参照の細線を十分には復元できない。
sigma=.0625ではnoisy stateに残る細線が保持されるが、純T2Iによる細部獲得と同一視しない。

## 学習済み追加部分のゼロ化と取り外し

可逆圧縮したFP32 overlayをstrict loadし、保存した初期1条件と学習後6sigmaの予測を
bit再現した。fine inputのrankは64、singular valueは.0019115～.0450332で、ゼロや
rank欠損のままではない。sigma=.25／noise911001のFP32 computeでは、lift直後の子差RMSが
.00051161、最終blockが1.81110だった。BF16のraw hidden差には丸めの影響も含まれる。

N4096・共通重み・学習済み`position_mix`を保ち、`fine_input.weight`と`phase`だけを
ゼロにした。追加学習はしない。同じ4noise平均のMSEは次の通り。

| sigma | 学習済み追加部分あり | 追加2行列だけゼロ | 追加部分を使うことによる改善率 |
|---:|---:|---:|---:|
| .0625 | .886827 | .882110 | -.53% |
| .125 | .664761 | .661233 | -.53% |
| .25 | .340564 | .338858 | -.50% |
| .5 | .113984 | .113512 | -.42% |
| .75 | .050699 | .050564 | -.27% |
| .95 | .076549 | .076950 | +.52% |

改善率は`(ZERO-FULL)/ZERO`。ゼロ化側は同じ単回推定のclean誤差をsigma²で割った値で、
通常のvelocity MSEとの等価性を使う。これらは別に学習した第3armではない。
ゼロ化後に元の2行列を復元し、学習後sigma=.25の保存予測とbit一致することも確認した。

同じHIGH10の共通重みから、別途lift全体を外してN1024へ戻した。
Euler40／CFG1／shift3／seed611809507、同じcaption・noiseによる純T2Iの差は次の通り。

| 追加学習なしの操作 | 操作前HIGH10に対するPSNR／SSIM |
|---|---|
| N4096のまま追加2行列をゼロ | 42.72dB／.997386 |
| liftを外してN1024へflatten | 42.66dB／.997340 |

前回HIGHのflatten差51.97dBより出力への直接的な影響は増えたが、目視ではどちらの操作後も
同じ衣装細部の乱れが残った。この生成距離は有用な情報量の割合でも、品質の改善率でもない。
取り外し側も全28 blockがN1024であることを実hookで確認した。

sigma=.25の1noiseでは、推論computeだけをFP32にしたvelocity MSEは.341338、
同じBF16入力境界のBF16 computeでは.340878だった。推論精度だけで改善する結果ではない。
これはFP32で学習した対照ではなく、学習中の丸めの影響までは棄却しない。

今回HIGH10の高noise改善には、共同学習で変わった共通重み等の効果も含まれる。
追加2行列の直接的な寄与だけで、前回HIGHに対する改善全体を説明してはならない。
位置混合の適正値、別の初期化・学習段階・学習予算、N4096の容量上限は今回確定していない。

## 時間とVRAM

同じRTX6000 Ada／1024角／batch1。評価直後のgapを除いたoptimizer更新間隔中央値は、
前回HIGH 1.781秒、今回HIGH 1.828秒。両者の最大allocated VRAMは20.39GiBだった。
今回の学習区間は途中評価・最後の生成を含め1894.95秒で、重み圧縮保存・後続decodeは別。
各1回の実測であり、小さい速度差をLR group変更の性能効果として一般化しない。

## 再現

`examples/anima_one_image_overfit_probe.py`に、前回と同じcheckpoint／companion／params／
selectionと別の保存先を指定し、以下を追加する。

```text
--updates 1000 --token-policy preserve_nd --comparison-baseline <LOW>
--lr-control-baseline <HIGH1> --lift-feature-lr-factor 10
--weights-format torch_gzip --execute
```

`--lift-feature-lr-factor`は検証スクリプト専用で、本番API／run184の設定を変更しない。
既定の1倍では元group構成を保ち、変更時だけ対象2 parameterを専用groupへ分ける。
parameterの重複・欠落と、変更前のgroupが前回HIGHと一致することを検査する。

reportは`--output <HIGH10> --nd-baseline <LOW> --lift-lr-baseline <HIGH1>`で作る。
`lift_lr_matrix_*`に教師／VAE／HIGH共通初期／LOW後／HIGH1後／HIGH10後を並べる。
`lift_lr_denoising_*`は既知教師からの4sigma単回復元で、純T2Iと分離する。
cropは同じ160角ROIのnearest2倍であり、生成した人物を追跡したROIではない。

`examples/anima_parent_token_diagnostics.py`は、`--experiment <HIGH10> --baseline <LOW>`、
companion／outputに加え、`--feature-zero-control --execute`を指定する。
追加部分をゼロにする検査ではN4096と学習済みposition mix・共通重みを保つ。
別の取り外し検査では学習済みliftを外してN1024へ戻す。いずれも追加学習をしない。

保存先は`outputs/audits/anima_one_image_lift_lr_control_20261018/`。
実験用FP32 overlayは本番checkpointの保存余地を消費しない別の私用領域へ可逆圧縮で保存する。
画像・latent・実験重みをこの文書へ埋め込まない。

## 本番保護と再開

着手前のrun184は132839-stepで既に異常終了していた。
logには`Anima RoPE region exceeds the native position range`があり、model／optimizer／stateの
緊急保存は全て成功していた。今回は停止操作をせず、この3ファイルのsize／SHA256を保護した。
実験開始元の固定129000-stepと、本番の再開元132839-stepを混同しない。

再開障害に対し`bbea3ac7`で、解析式のRoPEを固定長bufferの範囲で拒否する制約を修正した。
大きな座標だけ一時的な整数列を作り、保存bufferのshapeや通常範囲の計算は変えない。
full-canvas外や不整合なtileの検査はpartition adapterへ残す。
今回の1024角は元から範囲内であり、実行中の学習条件は変わらない。
修正後のコードでのGPU strict再読込でも、上述の6sigma保存予測がbit一致した。

全GPU検証の正常終了後、保護3ファイルのchecksumと全run設定を再照合し、
20:37 JSTにAPIで元の132839-stepから再開した。
本番は`target_native`の低N、U-Net／refinerなし、LR7.5e-7、元optimizer／stateを継承する。
実験重みは適用しない。空き14.00GiBに対して、次のcheckpoint一式＋5% headroomに
必要な13.67GiBを確保していた。API再開後も全設定は着手前と一致し、errorはない。
記録時点はcaption処理を含む通常datasetの初期化中で、再開後のoptimizer更新は未確認。

## 検証

- 3検証スクリプトと変更したbackend／testの`py_compile`・実importが通った。
- LR分離のCPU検査で、対象2 parameterだけのLR変更、coverage、位置係数のLR維持、
  非正・非finite factorの拒否を確認した。
- RoPE・分割・checkpoint復元・native parent等のCPU回帰95件が通った。
  初回10件はsandboxによる合成safetensorsの保存拒否で、必要な実行権限による再実行では成功した。
- GPUで1000更新、全生成・decode、FP32 overlay保存／strict再読込、2種類のablationが正常終了した。
- CPUで全36 latentのfinite性／native shape、前後および前回armとのVAE参照pixel一致、
  初期9 latent、context／4noise、全1000更新のsigma／warmup／clip、group LRとparameter集合を再照合した。
- 本番model／optimizer／stateのchecksumとAPI設定の不変を確認した。

frontend／API契約・本番LR設定に変更はない。commit対象は再現スクリプト、修正コード・test、
結果文書だけとし、教師画像や再現物の実体は含めない。
