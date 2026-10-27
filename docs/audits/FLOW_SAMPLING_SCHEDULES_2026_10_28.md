# FLUX.2 / Z-Image sampling修正 — 2026-10-28

FLUX.2のpreview用mu式・基底sigma列、Z-Imageの最終zero重複、scheduler設定の欠落を修正した。[仕様](../guides/FLOW_SAMPLING_SCHEDULES.md)に共通/個別処理と理由を記載した。新規API/default/YAML keyはなく、学習更新の時刻分布やlossは変更していない。

## 実装と参照

計画commit `20f6425e4`、実装source `fc4681f62`、最終probe `d5cc0f4b7`。[計画](../decisions/FLOW_SAMPLING_SCHEDULES_PLAN.md)、sanitized receipt（非公開証跡）。公式照合は[前回監査](TIMESTEP_SHIFT_CROSS_ARCHITECTURE_2026_10_27.md)の固定sourceを継承する。

共通層はdeep config clone・正の基底grid・有限値検査・Heun評価列への変換・edit suffixを所有する。FLUXのBFL経験muとZのmodel校正は個別helperに残す。Turboの固定shift3/dynamic-offを保ち、dynamic packageは元校正を使用する。Z loaderは全configを継承し、generation/previewはsourceとは別schedulerを使用する。Heunはnative stepを保ちstochastic/inverted設定を拒否する。

GPUで発見したpreview復帰時のCPU AdamW step tensorのCUDA移動も、両architecture共通の元device保持guardで修正した。既存のstage移動を保ち、値を変えずfinallyで配置を戻す。汎用optimizer全種類の承認ではない。

## CPUとfrontend

CPU重点 **142 PASS**、py_compileと実import成功、CUDA未初期化。BFL golden21条件、static/dynamic/linear/terminal/conversion、Heun積分とedit、nested config分離、native/swapped codec loopを確認。frontend型検査exit0、contract **89 PASS**。frontend source変更なし、build/browser再検証は行っていない。

広域quantized-capability suiteの14失敗は変更前mainでも再現した既存Ming/Iris manifest/API不一致で、修正範囲外。baselineは27 PASS・119 subtests。全suite成功とは扱わない。

## 固定GPUケース

RTX6000 Ada上の小型実DiTと合成conditioning/codec/imageを使用。公式重みがinventoryにないため、公式画像品質・全モデル速度・全adapter/hybrid/solver構成は未承認。生成はBF16-owned、FLUX previewはBF16-owned、Z previewは**FP32-ownedのみ**。

| case | 結果 | 秒 | peak allocated / reserved MiB | 確認 |
|---|---|---:|---:|---|
| flux-txt2img | PASS | 0.0700 | 8.353 / 22 | 参照max差 0 |
| flux-img2img | PASS | 0.0382 | 8.428 / 22 | 参照max差 0 |
| flux-inpaint | PASS | 0.0392 | 8.431 / 22 | 参照max差 0 |
| z-euler | PASS | 0.0574 | 9.905 / 22 | 参照max差 0 |
| z-euler_a | PASS | 0.0535 | 9.905 / 22 | 参照max差 0 |
| z-heun | PASS | 0.1102 | 9.907 / 22 | 参照max差 0 |
| flux-preview-update | PASS | 0.4613 | 16.509 / 22 | 実更新2回・state/RNG/mode保持 |
| z-preview-update | PASS | 4.1196 | 24.836 / 30 | 実更新2回・state/RNG/mode保持 |
| flux-cancel | PASS | — | — | cancel・source保持 |
| z-cancel | PASS | — | — | cancel・source保持 |

生成6条件のcandidateは独立に構成した参照scheduleと出力一致。旧版との出力差はschedule修正に伴うもので、旧画像の再現互換は保証しない。Heunの旧版比較は主張しない。previewは前後の2実更新が有限で、scheduler/optimizer値とdevice/RNG/modeを保持した。全ケース後のallocator allocated/reservedは0、子process終了を確認した。

秒は各tinyケースの単発wall timeで、warm/交互測定ではないため高速化率の根拠にしない。VRAMもprocess-local allocatorで、公式モデル/whole-driverの値ではない。

## 失敗履歴と範囲

1. batch1: probeがGPU移動をno-op化し、実stage後にCPU/CUDA不一致。probeのみ修正。
2. batch2: previewがCPU AdamW stepまでCUDAへ戻すproduct不具合。共通guardを追加し再検証。
3. batch3: tiny ZのBF16-ownedモデルはpreview前の初回学習finite guardで失敗。これは未承認のまま保持し、FP32-owned previewだけを受け入れた。原因をsampling修正済みと扱わない。

batch3の先頭7成功とbatch4の残り3成功を集約した。両source間の差はprobe fileのみでbackend byte差はない。失敗receipt/source/logと合成PNGをlocalに保持し、成功を上書きしていない。新たな削除は行っていない。

## run185の復旧

GPUは受け入れ済み。run185は保護したstep139399で停止中。最新mainとの整合・反映後、元全データ/設定から一度だけ再開し、942状態と実更新を確認する。現時点で本番復旧は未完了。

公式FLUX/Z重みの生成品質とBF16-owned Z学習finite条件は追加検証境界として残る。run185自体はAnimaであり、その復旧確認をFLUX/Z公式品質の証拠にはしない。
