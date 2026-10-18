# Anima学習中sampleとmatrixの差

2026-10-17。比較元はrun 184のbackupにある102624-step checkpoint。
`examples/anima_training_sample_audit.py`で検証した。

## 結論

旧sampleはBF16で初期ノイズ、CFG、Euler更新を計算していた。
matrixはFP32のノイズ・state・CFG・Eulerで、DiTの入力と演算だけBF16。
共通samplerを後者へ修正すると、同じ重み・ノイズ・sigma scheduleで
**最終latentと保存前RGBがmatrixに完全一致**した。学習sample用helperも
共通samplerと保存前RGBが一致した。

ただしmatrixの原寸PNGにも粒状感が残る。この修正はcheckpoint自体の
画質改善や、refinerを除去した結果の完全保持を保証しない。

## 比較条件

- Anima全28 block、旧来target-native swap、patch2、N1288、D2048。
  U-Net、SDXL-like、parent liftなし。
- Qwen2.1 VAE64ch/16x、正規化済み外部state `[1,64,1,56,92]`。
  1472×896に対する縦横1/16と一致。bridge内部80ch。
- FP32 weight、BF16 DiT autocast、FP32 VAE、SDPA、全canvas decode。
  同じCPU FP32 noise、seed611809507、Euler40、CFG3.5、negative空文字。
- `legacy_unet/trained_{run,portrait}_original.png/.pt`を参照。
  matrixとmatched比較は学習済みrefiner ON K128、shift3固定。
- 実run promptとportraitの2件。画質の絶対評価ではなく、経路差の測定。

| matrixとの差 | run prompt | portrait |
|---|---:|---:|
| 旧sampler、同じnoise/shiftの最終latent MSE | 0.00320168 | 0.000548924 |
| 同・RGB PSNR / SSIM | 29.46 dB / 0.984793 | 44.47 dB / 0.995797 |
| 修正sampler、同じnoise/shiftの最終latent MSE | **0** | **0** |
| 同・RGB最大画素差 | **0** | **0** |
| 修正した共通samplerと学習sample helperのRGB最大画素差 | **0** | **0** |

共通samplerのtxt2img/img2img/inpaintでstateとnoiseをFP32にし、
DiTへ渡す直前だけcompute dtypeへ変換する。CFGの差分もFP32で計算する。
VAEへはdecode直前にそのweight dtypeへ変換する。
CFGなし、partial strength、inpaintの保持領域もCPUで回帰検証した。

## 残る比較条件の差

1. 学習sampleのshiftは解像度依存で、このcanvasでは**3.776320036**。
   matrixの3固定とは異なる。修正後samplerもこの既存方針を維持する。
2. matrixはCPU FP32 generator、学習sampleはCUDA generator。
   同じ整数seedでも同じnoiseではない。精度修正でも乱数列は変わるため、
   改善前後の見た目をseedだけでpixel比較しない。
3. matrixはrefiner ON、再開したrunは所有者指定のOFF。103000-step sampleと
   102624-step matrixは本体の更新stepも異なる。
   以前のportrait/landscapeはbest quality等を指定し、runの定常promptは
   normal quality・fake screenshot等を含む。promptの違いも画風・textureを変える。
4. matrixはSDPA、実runはFlashAttention設定。同一noise/SDPAでの完全一致は
   実測したが、attention backend間のbyte一致を主張しない。
5. matrixは1/2に縮小して配置している。原寸cropを見ると元PNGにも
   不均一な細線・色面の粒状感があり、学習sample特有とは言えない。
6. latentの正規化・VAE・decode関数は共通。runのNは分割閾値未満で、
   sampleにも分割設定を渡しておらず、今回の差はtile境界由来ではない。
   学習用SplitLinearはweightを結合して同じ単一Linear演算を行う。
   sample時はevalで、TREAD・block dropoutの学習用経路も使わない。

## 保存形式

WebP品質80は所有者の意図であり、**既定を維持**する。
圧縮損失は今回の許容条件で、修正対象の生成誤差と分ける。
`sample_image_format: webp|png`を追加し、PNGは任意選択とした。
SSoTは`TRAINING_DEFAULTS`、YAMLは`sample.image_format`。
新規設定画面・実行中のsample設定・API・resume・filenameへ通す。
動画／音声のformatは変えない。

元PNGをWebP品質80へ保存したSSIMはrun 0.942713、portrait 0.965563。
任意PNG保存はどちらも画素差0。これらはcodec誤差で、モデルの画質指標ではない。
GPU helperの保存画素の試験では一時的なlossless WebPを使ったが採用せず、
最終的な任意PNG保存はCPUで完全一致を確認した。

## 検証と運用

対象テスト199件中196件pass。Ideogram4の3件は既存のcapability/forwardingと
テスト期待値の不一致で、変更前のstep-0実装でも同じ失敗を再現した。
本変更でIdeogram4の実装や期待値を変更しない。
変更Pythonの構文check・実import、OpenAPIのenum、CUDA未初期化のCPU検証を実施。
frontendの型・defaults読込・新規/編集/プリセット・live revision・取消/失敗・
原寸とpreview URLの経路を静的確認した。build/type-checkは所有者実行。

run 184は103476-stepで正常停止し、weight/optimizer/stateを保存。
再開先をそのcheckpointへ更新し、WebP、refiner OFF、LR7.5e-7、clip8で再開した。
backendは正規restart APIを使い、保存形式のschemaとlive設定のreadbackを確認した。
再開後103477-stepのon-demand sampleが成功し、1472×896の通常WebPとXMPを確認。
103479-stepまで有限lossで更新された。実sampleにもざらつきは残っており、
今回の修正をartifact解消済みとは扱わない。
比較画像・latent・reportは`outputs/audits/anima_training_sample_20261017/`。
GPU比較の`--old-ops`には`ace12c49`時点の`anima_pipeline_ops.py`を渡した。
