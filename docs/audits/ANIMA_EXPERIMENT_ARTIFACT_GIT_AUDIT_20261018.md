# Anima検証画像のGit収録監査

2026-10-18。対象HEADは`130cadf83ef7aa2a40bfa66beaf7ac58ee10c945`。
教師画像とその再現物をコミットしないという所有者の条件に従い、今回の
[低N／N保持比較](ANIMA_ONE_IMAGE_ND_CONTROL_20261018.md)、
[1画像過学習検査](ANIMA_ONE_IMAGE_OVERFIT_20261018.md)と過去の検証文書を確認した。
画像そのものはこの文書にも添付しない。

**今回の実験画像・再構成・過学習生成は未追跡で、mainのコミット履歴からも検出されなかった。**
一方、通常のコミット履歴とは独立したCodexのローカル復元用refが指すtreeに、
dataset previewのWebPが104個残存する。従って「`.git`内も画像実体が全てない」とはしない。

## 対象と方法

| 確認対象 | 範囲 |
|---|---|
| 現在の追跡対象 | `git ls-files`の2,596ファイル |
| 到達可能な全object | `git rev-list --objects --all`の67,251 object、5,236 commit |
| blob本文 | 全25,778 blob、計3,860,261,842 byteを`git cat-file --batch`で読み取った |
| 文書 | Markdown 3,556 blob版（`docs/`内3,172版）、`docs/`のJSON 602版を含む |
| バイナリ | 拡張子だけでなくPNG／JPEG／WebP／GIF／TIFF／BMP／PDF／ZIP／gzip／NumPy等の先頭signatureとNULを検査 |
| 埋め込み | image data URI、base64画像signature、SVG image要素、Markdown／HTML画像参照、LFS pointerを検査 |
| 数値JSON | 大きな配列の候補を抽出し、画像／latent本体か、測定値・項目一覧かを確認 |
| ref別の残存 | main、全branch／tag／remote-tracking、stash、Codex専用refの到達object集合を比較 |

これは記録時点のローカルrefから到達するobjectの監査である。
reflogだけで残るobject、到達不能object、未fetchのリモート履歴、外部のcloneやバックアップは
対象に含めない。コード全般の著作権・モデルライセンスの包括監査ではない。

## 現在と過去の文書

- 今回と過去のAnima／VAE swap検証の教師RGB、VAE再構成、教師に似せた生成、
  crop／matrix、raw latent／実験重みは、追跡ファイルと通常branch等の到達履歴に検出されなかった。
- 現在追跡中のPNGは`docs/audits/data/vae_swap_schedule_oracle_2026-10.png`の1個。
  解析的なGaussian mixtureの積分誤差グラフで、教師画素を含まない。
  生成コード`examples/vae_swap_sampling_method_probe.py`と画像を照合した。
- 履歴に残る`docs/rope_analysis/`のPNG 5個はRoPEの数式から作ったグラフ／heatmap。
  `ea7da29f`の生成コードと照合した。教師画像の再構成ではなく、現在のHEADでは削除済み。
- SVGは寿司emojiのアプリアイコン。過去のfaviconもUI用assetであり、検証教師ではない。
- 検出したbase64画像は、過去の`openapi.yaml`39版に共通する77 byteのPNG 1種類。
  復号して3×2 pixel、全画素RGB(70,120,190)の単色API例と確認した。教師由来の画像ではない。
  文書への教師画像data URI埋め込み、SVG内のimage要素、LFS pointerは検出されなかった。
- その他のバイナリはSentencePiece tokenizerとPiDのnull-caption embedding。
  後者はfloat32の`(1,300,2304)`配列で、コードの読み込み用途も空textの条件付けである。
  教師画像latentではない。JSONの大配列候補1件はbenchmarkの項目一覧で、画素配列ではない。

ローカル画像名を記した文書中の文字列は画像実体の収録ではない。
今回の`nd_matrix*.png`等や過去の`matrix*.png`等は画像リンクとして埋め込まず、
ignoredな出力先の説明だけを記録している。

## ローカル復元用treeの例外

次のtree objectに、`cache/dataset_previews/v1/*.webp`が104 blob、計1,110,750 byteある。

```text
061cba3b03512196c4d83c738b880b1ec4f74486
```

これを指すrefは
`refs/codex/turn-diffs/checkpoints/851b23da72fd98f081b5e47fafc5a176/67918572606c28e122fa08d1cd30bc70/1791814649603/d91feced-72db-4424-a655-1476567844d3`。
`git cat-file -t`は`tree`を返し、通常のコミットではない。
当該treeの`backend/core/datasets/previews.py`もdataset preview cacheの出力先と一致する。
権利が確認された配布素材ではないため、教師由来の画像と同じく非公開の検証物として扱う。

104 blobはいずれもmain、他のlocal branch、tag、remote-tracking ref、stashからは
到達しない。この復元用refだけから到達するため、通常の`git log --all -- <path>`や
現在の`git ls-files`だけでは見落とす。
mainだけを指定したpushの対象にはならないが、ref全体のmirror転送や`.git`のコピーには
含まれ得る。通常branchの履歴を書き換える必要があるという結果ではない。

この監査ではrefの削除やGCを実施しない。復元用treeの削除はCodexのローカル復元に
影響する別操作であり、Git全体からの完全除去を完了したとは報告しない。

## 今回のコミット境界

[文書規約](../README.md)に、教師画像・再構成・過学習生成・crop／grid・埋め込み画像・
復号可能な教師latentをコミットしない条件を明記した。
数値グラフと教師画素を含む比較図を区別する。

`git check-ignore -v`で、今回の`outputs/audits/`、過去の`local/verification/`、
現在の`cache/dataset_previews/`が既存ignore規則の対象であることを確認した。
ignoreは既存objectを除去せず、`git add -f`にも対抗しないため、stage本文の検査も必要である。
本監査の一覧・blob走査結果は`outputs/audits/anima_result_git_safety_20261018/`に保持する。

追跡するのは結果・条件・測定値・監査記録のMarkdownのみとする。
教師画素を含むmatrixやその複製を追加せず、実験重み／latentもstageに含めない。
backend／frontendの実装、API契約、run184の設定・状態には触れない。
