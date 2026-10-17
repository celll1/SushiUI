# Anima→Qwen VAE swapの共通化前後比較

2026-10-17。共通化前`a9f88584`と、共通化後`be977663`を実weightで比較した。
**既存v2 swap、ND保持parent lift、production U-netの3経路は、同じ経路の
共通化前後で予測・最終latent・画像がすべてbit一致した。**
新規既定値のv3 source-gridへの作り直しとは別の検査である。

## 条件と方法

- run 184、102624 stepの同じFull checkpointと、同じAnima companionを使用。
- Anima 28 block、D=2048。Qwen-Image 2.1 VAE、64ch、空間16x。
- 学習済みlocal refiner K=128を両側で継承。weightの更新なし。
- 人物seed `611809507`、風景seed `918273645`。promptは再実行scriptに記録。
- 1472×896、Euler 40 step、CFG 3.5、shift 3、negativeは空。
- RTX 6000 Ada。FP32 master weight、生成はBF16 autocast、SDPA、TF32無効。
  CFGとscheduler stateはFP32。

前revisionの`backend/`と`examples/`を`git archive`で別directoryへ展開し、
前後を別processで実行した。現在のcheckoutを巻き戻していない。
生成noise・text encoding・parameter形状・alignment宣言・U-net specも照合した。
full canvasの通常txt2imgであり、tiled生成の実weight比較は本検査に含めない。

512px相当の同じ入力stateについて、sigma=0、0.25、0.75、1の各点を
FP32/BF16それぞれで比較した。3経路×4点×2精度の**24条件すべてで
MSE=0、最大絶対差=0**だった。

## 実生成結果

Fはparent lift後の細格子N=5152、Cは元のtarget-native格子N=1288。
下表は各行の共通化前後を比較した値であり、異なる構造同士の一致を意味しない。

| VAE / Anima構造 | Prompt | 最終latent MSE | 全画像channelの最大画素差 | RGB SSIM |
|---|---|---:|---:|---:|
| Qwen 2.1 / flat 28C | 人物 | 0 | 0 | 1.0 |
| Qwen 2.1 / flat 28C | 風景 | 0 | 0 | 1.0 |
| Qwen 2.1 / ND保持flat 28F | 人物 | 0 | 0 | 1.0 |
| Qwen 2.1 / ND保持flat 28F | 風景 | 0 | 0 | 1.0 |
| Qwen 2.1 / U-net 2F→24C→2F | 人物 | 0 | 0 | 1.0 |
| Qwen 2.1 / U-net 2F→24C→2F | 風景 | 0 | 0 | 1.0 |

ND保持flatは既存の実験probe、U-netは`configure_training_topology`による
production初期化を使用した。U-netの全28 blockで実token数を記録し、
`[5152]×2 + [1288]×24 + [5152]×2`を確認した。
`token_lift=anima_parent_2x2_v1`が選ばれ、汎用teacher replayは追加されていない。
avg-pool、nearest delta、parent-average RoPE、refinerへのparent平均contextを保っている。

今回の前revision側の最終latentを、以前保存した検証結果とも比較した。
旧swapの人物・風景、ND保持flatの人物・風景、production U-netの人物の
5件はすべてbit一致した。基準自体の取り違えも検査した。

## 一致の範囲と新規既定値

保存済みv2 checkpointを読み、その上でND保持lift/U-netを初期化する場合の
回帰は検出されなかった。通常ロードは保存したv2宣言を復元し、v3へ移行しない。

**新規swap既定の`preserve_nd`→v3 `source_grid_v1`は、以前のAnima parent liftと
異なる初期化である。** codec view、橋渡し、latent-facing IO、noise domainが変わる。
この監査から「新規既定値で一からswapしても過去のAnima生成画像が保たれる」とは
結論できない。v3のND保持と、同じv3 flatに対するU-net初期出力保持は
[共通実装監査](VAE_SWAP_SOURCE_GRID_20261017.md)で検証しているが、
以前の実weight画像と同じになる画質受入は残る。

また、`latent_refiner: off`で学習済みbranchを取り外せば出力が変わる。
同じ画像を基準にする継続学習では`latent_refiner: inherit`を明示する必要がある。
今回の比較はそれを明示し、取り外しの影響を共通化の数値差に混ぜていない。

## 再実行と検証記録

`examples/vae_swap_commonization_parity.py`は`--execute`なしでは引数表示のみ。
`--source-root`で比較対象sourceを選び、`--baseline`で前回outputを指定する。
同一入力の確認後、予測・latent・全画像channelのbit一致をassertする。
matrixには各行のVAE・Anima構造・token数と、左右のrevisionを表示する。

```powershell
git archive --format=zip --output=<OUTPUT_ROOT>/before.zip a9f88584 backend examples
# ZIPを<BEFORE_SOURCE>へ展開後、それぞれを別processで実行する。
<REPO_VENV> examples/vae_swap_commonization_parity.py `
  --source-root <BEFORE_SOURCE> --revision a9f88584 `
  --checkpoint <RUN184_STEP102624> --companion-model <NATIVE_ANIMA> `
  --output <OUTPUT_ROOT>/before --execute
<REPO_VENV> examples/vae_swap_commonization_parity.py `
  --source-root . --revision be977663 `
  --checkpoint <RUN184_STEP102624> --companion-model <NATIVE_ANIMA> `
  --output <OUTPUT_ROOT>/after --baseline <OUTPUT_ROOT>/before --execute
```

ローカル測定値は`outputs/audits/vae_commonization_parity_20261017/`に保存した。
`after/comparison.json`が全数値、`after/comparison.png`が左右比較、
`historical.json`が以前の測定値との照合結果。

関連CPU回帰は**56 passed**。token-lift training、分割生成、Anima rewiring、
新規ND既定値、汎用出力保持を対象にした。CUDA未初期化で完了した。
追加scriptはpy_compileと実importを確認した。backend実装の追加変更はない。
run 184の設定・checkpoint・optimizerは変更せず、backend再起動やrun再開も行っていない。
