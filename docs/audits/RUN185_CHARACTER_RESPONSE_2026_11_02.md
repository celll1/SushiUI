# Run185 character response: checkpoint and early-step audit

2026-11-02。衣装・形状の特徴が以前より弱く見える生成について、original Animaと
run185の保存checkpointを比較した。実装、学習設定、serving modelは変更していない。
本記録は一つの固定seedに対する局所的な原因切り分けであり、全キャラクターの品質評価ではない。

## 判定の前提

Ownerの説明では、character-Aという名前だけで衣装は決まらず、変身前は黄色〜クリーム色の髪である。
作品・変身後の関連タグとの共起で紫髪が混ざり得る。髪型はほぼ一定。
したがって、名前中心のpromptで衣装や髪色が一致しないことを劣化と判定しない。
主な切り分けには、衣装と装飾を明示した固定promptを使った。実際のタグ列は非公開証跡に保持する。
額中央の宝石は、この条件で旧checkpointとoriginalに現れ、現checkpointで省略された
**比較上の形状指標**である。全衣装・全variantに必須という意味ではない。

生成promptと閲覧画像はownerが許可したgeneral/sensitiveに制限した。
実datasetの参照画像は現APIでgeneralとexact source pathを照合した1件のみ。個別IDは非公開証跡に保持する。
このportraitも一つのvariantの参考であり、全生成の正解画像とは扱っていない。
生成media、比較grid、latents、詳細prompt、source pathとrating証跡はignored出力に保持し、Gitには追加しない。

## VAEは不変

run185のU-net/CNN denoiser構造をVAE変更と混同した「独自VAE」という説明は誤りだった。
checkpointへのVAE同梱は、VAEの学習・変更を意味しない。

original Anima用`qwen_image_vae.safetensors`を正規loaderで変換し、139399・218514・242174の
`first_stage_model.*`と全194 tensorsをCPU上で照合した。全て完全一致で、missing/extra/differentは0、
最大絶対差は0。正規化したFP32 stateのSHA256はいずれも
`841c95b5c596e9d62cea4d03752b1a0bcb25b0bfcfe166ce181408876f1efe87`。
外部VAE・同梱VAEの両loaderとも同じ`QWEN_IMAGE_VAE_CONFIG`を使用する。
VAE変更は今回のcheckpoint差の原因候補から除外する。

## 比較条件と再現性

| Model | SHA256 |
|---|---|
| Run185 step242174 | `3fd57311ddb750e197983ad8a333768e71422e9ebc7a6713f14ceb984003080f` |
| Run185 step218514 backup | `51dff77580579af05e8599990f535f365f2b50835e5c71ef9a05944fa735591e` |
| Run185 step139399 protected | `da0cf64af1ca5d137d9ffe108179593ef1ba1e801ba17f28f796b3f016b42d1a` |
| Original anima-base-v1.0 | `bd43b7cffe1ed1153d9c41e7beb2f18cb1273eafbaa3af3edd6a173dc90a006e` |

run185三者のdenoiser topology specも同一。Originalはnative DiTであり、originalとの比較は
学習差とtopology差の両方を含む。218514対242174は同じtopology同士の比較である。

同じQwen3 TEを使用した。実際のpositive/negative埋め込み、token IDs、mask、初期Gaussian noiseは
各prompt条件の全4モデルでtensor完全一致。schedulerと寸法も共通にした。
checkpointをローカル比較processへ読み込み、serving modelを切り替えていない。

- Owner画像11772のprompt/negative・960×1696・seed4285265134・Euler20step・CFG7・shift1を再現。
  初期CFG制限on（0.025、sigma_min 0.9）とoffを各モデルで生成した。
- 名前中心のgeneral promptでも、36step・CFG3.5・shift3・初期CFG制限offを各モデルで生成した。
  これは条件応答の補助比較であり、固定衣装の正誤判定には使わない。
- 計12生成、8本の全224stepについて更新前後のxt、x0、両枝velocityを保存。
  current/onは元のgallery画像と画素完全一致。保存した予測・latentは全て有限。
- 段階切替・LLM adapter交換の10生成と、CFG片枝交換の5生成を追加した。
  切替harnessの全current・全old対照も、それぞれ元の比較画像と画素完全一致した。
  27最終画像のうち、一部はharness再現性のための重複対照である。

captureのCPU同期や別途decodeを含むため、実行秒数を通常生成の性能比較には使わない。

## 初期のpositive応答への局在

ここでoldは218514、currentは242174。表は全て元の20step条件である。

| 交換条件 | 額中央の宝石・構造についての目視結果 |
|---|---|
| current全step | 額中央の宝石を省略 |
| old全step | 額中央の宝石あり |
| oldの両枝を最初2step、その後current | 宝石あり。old側に近い構図を維持 |
| oldの両枝を最初4/8step、その後current | 宝石あり |
| currentの両枝を最初4step、その後old | 宝石は戻らず、current側の構図を維持 |
| current本体＋old LLM adapter | 宝石は戻らない |
| old本体＋current LLM adapter | 宝石あり |
| **uncondだけold、全step** | 宝石は戻らない。青紫方向への配色変化・輪郭付近の強い色が生じる |
| **uncondだけold、最初2/4step** | 宝石は戻らない。配色・陰影は変化する |
| **positiveだけold、全step** | 宝石あり。色調・陰影はold両枝と一致しない |
| **positiveだけold、最初2step** | **宝石あり。その後18stepをcurrent両枝に戻しても残る** |

最初2stepはsigma 1.0/0.95から0.9へ進む区間である。この例の形状分岐は高ノイズ域の
positive応答に強く依存し、後半16〜18stepのcurrent推論でも旧側で生じた特徴を保持できる。
「全てのstepで知識が失われた」「uncondだけが原因」「VAEが異なる」という説明は、この結果と合わない。

ここでuncondは**元の非空negative promptを条件にした枝**を指す。
空promptのunconditional枝や全negative promptについて同じ結果を保証しない。
枝を混ぜた各caseでは、step1の交換していない枝がcurrent基準とtensor完全一致することも検証した。

同じ初期xtに対する218514→242174のpositive velocity差はRMS 0.13363、negative側は0.03602。
各旧枝RMSに対してそれぞれ11.99%/3.03%。変化のchannel別全画面共通成分のenergy比は
positive78.38%、negative65.21%。初期条件応答の変化には大きな色調成分がある。
ただし、このenergy比は特徴の忠実度や、宝石省略の原因成分を測る値ではない。

初期CFG制限も通常通り適用している。step1のeffective CFGはcurrent3.272、old2.771。
step3以後は両方7。**同じnominal設定・制限則でも、effective CFGは予測次第で異なる**。
片枝・段階交換はこれを含む介入であり、固定effective CFG下での純粋な形状差の検証とは区別する。
混合枝は学習時の対になった予測分布から外れるため、そのまま製品機能として採用する根拠にはしない。

## Originalと暗化の関係

Originalの元prompt/onでも額中央・肩・腰に宝石を描く。今回の形状はoriginalにも存在する。
一方、offの20step・CFG7・shift1ではoriginalと218514も大部分が暗色の平面になり、人物が上端へ
小さく出る。current/offも著しく暗くなる。初期CFG制限は全体破綻を改善するが、
currentで省略される個別形状まで自動で復元する方式ではない。

名前中心のpromptではoriginalも別衣装になり、139399は線画寄りになる。
これらから「古いほど常に忠実」「名前だけで変身後衣装が必須」とは結論しない。

## 学習側の手掛かりと未確定事項

step242174の保存exposure ledgerでは、主な`character-A` groupの最終記録は129300、
差は112874step。別表記も最終117336/94933で、最近の記録はない。
同じledger内には242174までの別concept記録があり、ledger全体が古いだけではない。
現在の設定はcharacter focus8batch、3〜5倍のbatch multiplier、replay_interval0、least_mean priority。
長い他concept更新による干渉・replay不足は調べる価値がある。

これは**そのgroupとして記録された露出の不在**であり、関連画像・自然文・未分類画像を一切
学習しなかった証明ではない。データ変更前後の対照学習を行っておらず、原因loss、特定dataset、
optimizer stateの不具合、U-net/CNN自体の設計問題は特定していない。

測定から優先して調べる対象は、高ノイズ域のpositive応答の保持である。
学習側なら旧checkpointの高ノイズ予測を保持する対照と、concept間の再提示間隔を短くする対照が考えられる。
生成側の更新幅・CFG制御だけで、同じ意味情報が回復するとまでは確認できていない。
複数seed・別キャラクター・固定effective CFGでの検証が、一般化と改良採用の次の境界となる。

## 証跡と運用状態

数値receiptとscriptは`local/character-fidelity-20261102`、生成media/traceは
`outputs/character-fidelity-20261102`。主要receiptは`vae-identity.json`、`receipt.json`、
`trace-summary.json`、`ablation.json`、`branch-ablation.json`、`branch-numbers.json`、`final-status.json`。
各caseのSHA256と全設定はlocal receiptに記録した。

backend再起動、serving model切替、run185停止/再開、学習設定変更、moments変更を行っていない。
完了時にserving generation identityの不変、学習停止・生成idle、ownerの`frontend/.package_hash`の
SHA256不変を確認した。プローブは台帳で管理し、削除は別途owner許可とfresh dry runを必要とする。
変更はこの監査文書と索引のみで、backend/frontendの実装や既定値は変更していない。
