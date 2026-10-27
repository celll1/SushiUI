# Anima sampling shift受入 — 2026-10-27

生成と学習中samplingを公式と同じ固定shift3.0へ揃え、変更可能にした。
実装`d7fbb4a63`、計画`a697f7965`。共有・個別処理の理由と公開設定は
[仕様](../guides/ANIMA_SAMPLING_SHIFT.md)、[計画](../decisions/ANIMA_SAMPLING_SHIFT_PLAN.md)を参照。

## 実装表

| 経路 | 実装・確認 |
|---|---|
| txt2img/img2img/inpaint | 共通generation timestep_shiftをAnima3経路で消費。CPU実ループでFP32/BF16・省略/1/3/7を確認。 |
| queue/loop/restore | 既存共通transport/UIを再利用。新たな送信経路を重複追加しない。 |
| step0/定期/on-demand | 共通context/dispatchへanima_sample_timestep_shiftを配線。実on-demand2枚でGPUとmetadataを確認。 |
| YAML/API/preset/edit | sample.anima_timestep_shift、中央default3.0、旧省略設定の補完。 |
| live設定 | revision保護・旧client省略時の保持・他architecture拒否。実CFG変更後の原設定復帰も適用確認。 |
| 画像/monitor | 有効shiftをPNG/WebPmetadataへ常時記録しmonitor表示。generic aliasでgallery復元も可能。 |
| 学習 | ノイズ分布・loss・CNN構造・epsilon・optimizerはsampling変更から独立。 |

CPU244件+6subtests成功、全変更backendのpy_compileと実importをCUDA未初期化で確認。
frontend契約89件、型検査exit0、隔離production build exit0。
初回のCPU失敗には追加テストの不備と、変更前mainでも再現した3件の古いfixture/consumer検出が
含まれた。fixtureを現行flags/Map/共有Iris委譲へ追従し、assertionの目的を維持して再検証した。
途中のfrontend型不足も修正し、失敗と最終成功を別ログに保持。
ブラウザーはlogin画面のため認証後UIの受入は未実施。静的成功から推定しない。

## 一度の停止・公開・本番復旧

元step **128082** の重み・対応optimizer・全データ設定をfresh保護。
停止1回、専用APIのbackend再起動1回、start1回。最新mainとの祖先関係とowner変更保持を検査してff-only反映。
公開default/OpenAPI・元loaded modelを確認し、YAMLはsample.anima_timestep_shift=3.0の追加だけを許可。
実step **128108**、有限loss **0.242957354**、**942named restored/0fresh**、
正しい元checkpoint/optimizerとfirst_optimizer_updateを確認した。
CNN eps **1e-10**／194FP32 tensors、元全データ・その他設定、checkpoint保存5000step、HF設定を維持。
probeで学習した重みや縮小datasetを本番へ入れていない。

## 実画像

元prompt・seed・1472x896・40stepを共通にして、再開済みtrainerから通常のon-demandで生成。
PNGを直接保存し、CFGとshiftのmetadata/実request結果を照合した。実画像はignored領域に保持。

| CFG | 実学習step | shift | seed | 解像度 | 推論steps |
|---|---|---|---|---|---|
| 5 | 128122 | 3.0 | 611809507 | 1472x896 | 40 |
| 7 | 128137 | 3.0 | 611809507 | 1472x896 | 40 |

目視所見: CFG5/7の両方で前髪と外周の髪束の境界線が明瞭で、以前の2枚に見えた線周辺のにじみは軽く見える。CFG7は目・髪の輪郭がやや強いが、細線の重なりや目鼻の描き癖は残る。塗りは平坦なアニメ調であり、微細な毛髪テクスチャの回復を示すものではない。CFG5/7とも主題は保たれ、大きな崩壊は見られない。前回からの重み差と今回の15step差を含むため、shift単独の品質効果やCFG7の普遍的優位は主張しない。

2枚の間に学習は **15step**進んだ。
以前のCFG5/7（step104093/104110）からも重みが進んでいるため、同一重みのshift単独比較ではない。
改善・差異をshiftだけの効果、学習不足の解消、CNN構造の十分性の証明にはしない。
CPUでは以前のauto51.6763が最終sigma.569899→0、固定3.0が.071429→0と確認したが、
旧画像にshiftは埋め込まれておらず、旧実行時sigmaを直接採取した証拠ではない。

比較後、CFG **3.5**／**webp**／
sample_every **1000**へ復帰しrevision適用を確認。
shift **3.0**は保存設定として維持。non-sample YAMLは比較前と一致し、runは継続中。

機械可読receipt（非公開証跡）。設定・ソース・ログ・画像・復旧証跡を保持し、
新規artifactの削除は行っていない。
