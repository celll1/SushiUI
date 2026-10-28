# Anima Generate / training sample parity 調査計画

## 目的・制約

run185の学習中sampleでは見られなかった黒余白・崩れた文字・UI風の生成が、
Generateで多発する原因を処理ごとに調べる。run185はstopped139399を維持し、
本番start・モデル切替・backend restartは行わない。mainのowner変更を保持する。
既存隔離worktreeのcodex/anima-generation-path-parityで作業する。

## 比較の順序

1. 保存checkpointのconfig/topology/全部品の選択・dtype・非永続bufferを調べる。
   DiT、LLMAdapter、追加CNN、embedded VAEの復元をtraining loadと照合する。
2. 同一prompt/negative/seed/解像度/steps/CFG/shiftを固定し、既存APIの出力と
   隔離したtraining sample呼出しを比較する。オプションを一度に原因扱いしない。
3. token IDs/masks、Qwen embeddings、LLMAdapter、位置埋め込み、初回model予測、
   最終latent、VAE復号を比較し、差が最初に発生する箇所を限定する。
4. 不整合が実証された箇所を最小限修正し、CPU回帰・compile・CUDAを初期化しない
   実import、同条件の実重みGPU比較を行う。失敗履歴・設定・生成画像を保持する。
5. 調査結果と未検証境界をdocsへ記録しCo-Authored-By付きでコミットする。
   mainへの反映・backend再起動は具体的な修正結果を確認して扱う。

## 現時点の証拠

Spectrum OFFでも再現。fusion OFFは元の黒余白画像とimage_hash一致。
負のprompt重みを外した比較でも中心の顔と黒余白は残る。色ムラ除去0/100は
同seedで構図・輪郭・黒帯を変えず、色の差を生む。これらだけを原因と断定しない。
Anima safetensorsのgeneration loaderは共通FP16指定をBF16に上書きするため、
「Generateのtext encoderがFP16」という仮説は棄却。trainingはFP32 load後に
frozen TEをBF16へcast、VAEはFP32。generationはBF16 load、保存DiTはassign=Trueで
FP32のまま、VAEはBF16。保存されないLLMAdapterのRoPE bufferの差を調べる。

証拠はmain checkoutのignored local/anima-generation-output-parity/に保存する。
実データセットの画像は開かず、生成画像だけを目視する。全体の画質・学習品質は
限定的な経路比較だけで承認しない。

## 実施結果

外部Qwen3誤解決を修正し、CPU/GPUの経路比較を完了。詳細と残るprompt条件の境界は
[実装・監査仕様](../audits/ANIMA_GENERATION_COMPONENT_PARITY_2026_10_28.md)に記録。
承認後、TE修正`fdae36071`を最新mainへff-only統合し、専用APIでbackendを1回再起動した。
同じcheckpoint・保存済み生成設定を保持し、実サーバーで正しいQwen3の選択と
missing0/unexpected0を確認した。run185はstopped139399を維持。
実生成例はコミットに含めていない。詳細は上記監査の「承認後のmain統合・本番公開」を参照。
