# 生成timestep shift横断調査 — 2026-10-27

追記（2026-10-28）: 下記は調査時点の履歴。D1〜D3の後続修正と検証は[FLUX/Z修正監査](FLOW_SAMPLING_SCHEDULES_2026_10_28.md)を参照。

対象sourceは`670496e64`。調査のみで、生成・学習のproductコードや設定は変更していない。
Anima既修正のVAE swap適用範囲と、全20生成architectureのschedule所有者を確認した。
CPUの時刻列・小型dummy denoiser・既存回帰で確認し、公式重みのGPU品質確認は実施していない。

## Run176とAnima VAE swap

**Run176も旧auto shiftの対象で、現在の共通経路では修正済み。**
Run176はQwen-Image2.1 VAE（64ch・H/W圧縮16）、`preserve_nd`のAnima。
txt2imgは`latent_geometry()`の外部codec格子、img2img/inpaintは実latent格子から
旧`calculate_shift_anima()`を呼んでいた。学習previewも同じtxt2img関数を使用していた。
したがって通常Animaだけの問題ではなかった。VAE交換後もsampling契約はAnimaが所有し、
Qwenの元denoiser用scheduleを自動流用するものではない。

1472x896・40stepで、旧sourceを再実行した値は次の通り。

| codec | 旧入力cell数 | 旧auto shift | 旧最後の正sigma | 現在の既定shift | 現在の最後の正sigma |
|---|---:|---:|---:|---:|---:|
| Anima native16ch / stride8 | 20,608 | 51.676338 | 0.569899 | 3.0 | 0.071429 |
| Run176相当Qwen64ch / stride16 | 5,152 | 3.776320 | 0.088281 | 3.0 | 0.071429 |

これらの旧値はsourceと解像度からの再構成で、過去の画像に記録された実測値ではない。
VAE swap側の差はnativeより小さい。過去のジャギーやぼけ全体をshiftで説明しない。
Run176ではbridge単体での劣化も別途確認済みで、
[既存bridge調査](ANIMA_OWNER176_BRIDGE_CAPACITY_2026-10.md)の未解決点は残る。

実装`d7fbb4a63`は3生成loopと共通training sample経路を更新済み。
Run176は停止中step187906。現在のAPI実効値は3.0、旧保存YAMLにこのkeyはなく、
中央defaultで補完される。YAMLを勝手に編集したりrun176を起動したりしていない。
今後このversionで通常起動すれば新しい既定値を使用するが、旧画像の再生成や
run176の公式重みGPU確認は未実施。明示設定すればその指定値を使用する。
学習更新用sigmaはuniform0..1でmorph無効・adaptive off。sample用shiftとは独立している。

Native16ch/stride8とswap64ch/stride16の3経路、default/1/7の計18実CPUloopで、
各modelへ渡る時刻列が要求したshiftと一致することを確認した。

## 新規に見つかった不整合（未修正）

### D1: FLUX.2の学習previewだけ異なるmu式

通常生成の`_flux2_compute_empirical_mu()`は公式BFLの区分的な経験式と一致する。
学習中sampleの`_flux2_compute_empirical_mu_for_sample()`は
`0.5 * (log(1 + L) - log(N))`であり、別の式になっている。
4096tokens/40stepで公式と生成はmu2.081574796、previewは2.314565412。
7token数×3step数の21条件で生成の式が公式と一致し、previewとの差を記録した。
Animaのcell数取り違えとは別の、共有化されていないscheduleの不整合である。

### D2: FLUX.2の基底sigma列が公式と異なる

通常生成txt2img/img2img/inpaintと学習previewは、schedulerへstep数だけを渡す。
一部では`linspace(1,1/N,N)`を作っているが、実際の呼び出しには渡していない。
公式Diffusersはこの列を`sigmas=`として渡す。
標準dynamic Euler/1000train-timesteps、4096tokens/40stepの生成で、
現在の最終正sigmaは0.00796122、公式基底列では0.17051429。
これは実schedulerのCPU比較。画像品質の優劣は未測定で、
他solver、`use_flow_sigmas`、shift_terminal等の全組合せを一括承認しない。

### D3: Z-ImageのEuler末尾がzero重複

通常3経路とtraining previewは`sigma_min=0`とstep数でscheduleを作る。
この結果、最後のmodel評価時点がsigma0で、次も終端0となる。
40stepのうち最後のEuler更新幅が0になり、公式の正sigmaからcleanへの最後の更新と異なる。
公式Turbo公開設定は**固定shift3.0、dynamic無効**。muを計算してもこの設定では無視される。
その実設定で現在は最後の評価sigma0、公式明示基底列では0.07142857。
dynamic設定も別途比較した。Animaと同じ「巨大な自動shift」ではなく、基底列の問題。

## 全architectureの確認表

「同種なし」は今回のsource範囲でAnima式の誤適用を確認しなかったという意味。
全sampling機能・codec・公式画像の品質が正常であるとのGPU承認ではない。

| architecture | scheduleの所有・判断 | 学習中sample / 調査結果 |
|---|---|---|
| SD1.5 | DDPM/各solverのモデルscheduler設定を共通factoryで継承。Animaのarea式なし | 共通SD sampling。flow/codec製品ごとの別契約は別途必要 |
| SDXL | SD1.5同様。latent正規化shift_factorとtimestep shiftを混同しない | 同種なし。全solver品質の保証ではない |
| Z-Image | patch後cell数でmu、公開Turboは固定3 | D3。loader/previewのconfig一部再構築も後述 |
| FLUX.2 | packed target token数から公式経験mu | D1/D2。previewの独立式を共通化すべき |
| Anima | 固定scalar3、VAE swap/hybridも同じ共通loop | 既修正。18追加CPUloopとAPI実効値確認 |
| Lens | packed target token数からLens経験mu、3生成loopで明示sigmas | previewも同じloopを使用。同種なし |
| Krea2 | packed token数、baseはdynamic、distilledは固定mu1.15 | previewも共通loop。同種なし、custom config留意 |
| Qwen-Image2.1 | vendored pipelineで実token数とmodel scheduler configを使用 | previewも同じpipeline。同種なし、config欠落fallback留意 |
| Ideogram4 | pixel解像度に依存する固有logit-normal gridを明示 | previewも共通denoise。同種なし |
| MiniT2I | 固有clean-time0→1のuniform inference grid | previewも共通loop。Animaのarea式なし |
| SenseNova U1.5 | native time方向へ変換して固有scalar shift | shared native flow契約。Animaの式へ統合しない |
| SenseNova SDXL Chimera | clean-time方向、固有shift/parameterization | previewは同じnative ops。Animaの式へ統合しない |
| Ming-Image0.1 | patch後cell数、pinned upstreamの解像度依存muを維持 | previewも同じpipeline。大gridでendpoint変更は元実装由来 |
| Iris-3B | saved flow configのnone/sd3/flux law、RGB patch-token数 | previewも共通runtime。解像度依存は公式に明示された仕様 |
| MOSS-Image | native shift5とtraining-gridへのsnap、solverへ渡す時に二重shiftを防止 | previewもnative scheduler/loop。同種なし |
| LTX-2.3 | インストール済みDiffusersとcodec派生3経路は固定max側mu | previewもpipeline。現行upstreamとのversion差を後述 |
| MiniMax-H3 | 固有video12/audio3の2grid | 画像preview未対応。Animaの式なし |
| ACE-Step1.5 | 蒸留step表、別step数は固有shift gridからsnap | training preview未対応。画像cell数を使わない |
| MiniMax Music3 | package scheduler configと明示sigma列 | generation-only。画像cell数を使わない |
| YuE2 | ARはdiffusion shift対象外、NARは保存configの時刻変換と固有ODE | sample preview対象外。画像cell数を使わない |

## 設定継承・upstream差の留意点

- **LTX**: installed DiffusersとSushi codec派生は同じmax側muを使用する。
  今回取得した最新upstreamでは`latents.shape[1]`を使う方式へ変わっている。
  インストール版の再現と最新仕様への更新を区別する。新version/codec/長さ依存gridの
  GPU確認なしに置き換えるべきではなく、現時点でSushi固有不具合とは確定しない。
- **Krea2**: defaultの256/6400・0.5/1.15とdistilled1.15は公式と一致。
  ただしlocal helperはこの定数を使い、公式のようにscheduler configから毎回読まない。
  custom packageのcalibrationを変更した時には無視するリスクがある。
- **Qwen2.1**: 正規modelでは8192/0.9、dynamic有効、terminal0.02を引き継ぐ。
  directory/single-file loaderのconfig欠落fallbackは汎用schedulerを作り、これらを失う。
  正規配置が今回壊れているとの意味ではないが、silent fallbackは拒否か明示復元が必要。
- **Z-Image**: loader/previewはschedulerを一部fieldだけで再構築するため、
  custom packageのterminal/time_shift_type/endpoint等を失い得る。公開Turboの固定3は保持される。

## 修正方針とGPU確認項目

最初にD1/D2/D3を別変更で直す。FLUX.2のmuとgrid作成はgeneration/previewで共有し、
公式式・target token数・steps・入力scheduler configを一か所へ集約する。
Z-Imageのgrid/cloneは同一architecture内で共有し、configを完全継承する。
共通部品はfinite/positive検査、scheduler clone、receiptとsigma列の整合確認が適切。
Anima固定scalar、FLUX経験mu、Qwen terminal、MOSS grid snap、逆time方向や蒸留表は
意味が異なるため、全モデルを単一shift3へ置き換えない。

修正後CPUで解像度/steps/VAE swap、txt2img/img2img/inpaint、定期/on-demandの同一条件gridを比較する。
GPUは同じ重み・seed・promptで旧/修正を1停止枠にまとめ、有限値、出力、時間/VRAM、
denoise強度と最終更新、sampling後のtrain状態復帰を確認する。
Run176の品質を判断するなら同じcheckpointでshift旧3.776320/新3とbridgeを分けた比較が必要。
今回はrun185停止・再開・モデルload・server再起動・画像の新規生成は行っていない。

## 検証・証跡

CPU数値照合: FLUX mu21、sigma列12、Anima実loop18条件。
既存回帰: **479 passed, 36 skipped, 381 warnings in 86.50s (0:01:26)**。CUDAは未初期化。
初回はCUDA専用36件がCPU用stubと衝突して失敗（CPU479件成功）。ログを保持し、
CUDA不可を明示した再実行で専用36件をskipした。product sourceを修正した試験ではない。
frontend/API変更なしのdocs-only調査のため、frontend build/browser再検証は実施していない。

[機械可読結果](../reference/validation/TIMESTEP_SHIFT_CROSS_ARCHITECTURE_2026_10_27.json)にsource SHA、
取得upstream revision、sigma全列、run176実効設定とrun185継続証拠を保存した。
ローカルのログ・既存画像・元設定は保持。新しい大容量probeは作っていない。

## 一次資料

- [Anima公式scheduler](https://huggingface.co/circlestone-labs/Anima-Base-v1.0-Diffusers/raw/main/scheduler/scheduler_config.json)
- [BFL FLUX.2 sampling](https://github.com/black-forest-labs/flux2/blob/main/src/flux2/sampling.py)
- [Diffusers FLUX.2](https://github.com/huggingface/diffusers/blob/main/src/diffusers/pipelines/flux2/pipeline_flux2.py)
- [Diffusers Z-Image](https://github.com/huggingface/diffusers/blob/main/src/diffusers/pipelines/z_image/pipeline_z_image.py)
- [Z-Image-Turbo公開scheduler](https://huggingface.co/Tongyi-MAI/Z-Image-Turbo/raw/main/scheduler/scheduler_config.json)
- [Diffusers Krea2](https://github.com/huggingface/diffusers/blob/main/src/diffusers/pipelines/krea2/pipeline_krea2.py)
- [Diffusers LTX2現行](https://github.com/huggingface/diffusers/blob/main/src/diffusers/pipelines/ltx2/pipeline_ltx2.py)
- [Ming pinned pipeline](https://github.com/inclusionAI/Ming-Image/blob/3515cd7b1e3049fc517eed7d35020251cd06519a/diffusion/pipeline.py)
