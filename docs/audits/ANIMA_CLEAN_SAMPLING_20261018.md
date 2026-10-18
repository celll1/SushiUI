# Anima clean側の推論刻み比較

2026-10-18。run184を停止せず、固定checkpointで40／80／160stepと
clean側だけの細分化を比較した。対象はcharacter-B、character-C、
character-Dの全身prompt各1件、共通seed1個。

## 結論と限界

顔・髪・衣装の輪郭の乱れ、背景のモザイク状の色面は、clean側だけを
細分化してもほぼ残る。80／160stepでも一貫した解消は確認できない。
全区間の刻みを変えると、character-Bの80stepでは人物の大きさと配置、
character-Cの160stepでは脚の描写なども変わる。step数と画質は単調に対応しない。

**今回の範囲では、40stepの終盤の積分刻みだけではartifactを説明できない。**
これは同じ学習済みvector fieldの評価点を増やした実験であり、
clean側の追加学習の効果、ND変更の効果、VAE自体の再構成誤差は未測定。
160stepを正解画像や収束の証明として扱わない。
より狭いclean領域、別seed・prompt・checkpointまで一般化しない。

## 固定した条件

- checkpointは全12枚とも129000step。
  SHA256 `e142f88294db794c5e5422cbd7c12fe7f475c0cb881396b43f44810bbb7298ca`。
  保存のretentionに備えて同一volumeのhard linkを保持し、重みは変更しない。
- 以前の6画像はlive128070stepであり、今回は全身promptだけを再利用する。
  古い画像を40step列へ流用せず、全列を同一129000stepから新規生成する。
- Anima flat ssDiT、全28block、patch2、N1024、D2048。
  旧来target-native swap、alignment v2、bridge内部80ch。
  hidden grid／parent lift／U-Net／SDXL-like／refinerなし。
- Qwen-Image2.1 VAE、64ch、縦横16倍圧縮、per-channel正規化。
  1024×1024に対する外部stateは`[1,64,1,64,64]`。
- Euler、CFG3.5、seed611809507。CUDA FP32 noiseを一度作り、
  同じtensorを全列・全promptで使う。text条件も一度encodeして固定する。
- weight／state／CFG／Euler／VAEはFP32、DiTはBF16 autocast。
  CUDA matmulとcuDNNのTF32は無効。
  FlashAttentionを指定し、masked callのnative fallbackを実行ログで確認した。
- full-canvas decode、tilingなし、PNG。縮小matrixと原寸matrix、
  固定160×160領域のnearest-neighbor2倍拡大を保存する。

共通promptは次の通り。characterだけを置換する。

```text
<PRIVATE_PROMPT: fixed character/composition/lighting conditions>
```

```text
<PRIVATE_NEGATIVE_PROMPT>
```

## 刻みと実測

| 条件 | Euler更新数 | CFG込みDiT forward数 | 最後に評価するsigma |
|---|---:|---:|---:|
| 通常40 | 40 | 80 | 0.074912906 |
| 通常80 | 80 | 160 | 0.038440388 |
| 通常160 | 160 | 320 | 0.019476000 |
| 40のclean側を細分化 | 52 | 104 | 0.018728226 |

52stepは40stepの先頭36区間をそのまま使い、最後の4区間
（sigma≤0.259758413）をそれぞれ物理sigma上で4分割する。
40stepの元の境界を全て残す。モデルへ渡すtimestepは共通samplerのBF16変換に従う。
通常160よりわずかにcleanに近い点まで評価するが、高noise側の経路は40と同じ。
全3件で36区間後のlatentは40と52の間でbit単位で一致した（MSE0、最大差0）。

| 40と52の全画像RGB差 | MAE（0–255） | PSNR | SSIM |
|---|---:|---:|---:|
| character-B | 2.444 | 35.90dB | 0.986445 |
| character-C | 2.191 | 37.09dB | 0.987422 |
| character-D | 1.910 | 37.67dB | 0.988912 |

これは変化量であり、artifactが何%減ったかを示す品質スコアではない。
固定領域の顔SSIMは0.9873–0.9888、衣装は0.9886–0.9901。
画像の拡大比較では細部の乱れの系統的な解消は見られなかった。
人物が移動した80stepのcharacter-Bも、領域を追い直さず同じ座標で表示する。

## 実行と再現

`examples/anima_clean_sampling_probe.py`は既存の`sample_txt2img`を使用し、
通常scheduleまたは末尾だけを細分化したschedulerを渡す。
実行は既定でdry-run、GPU処理には`--execute`が必要。
`--check-only`はCPUで境界保持・単調性・定数fieldの積分を確認する。
モデル／encoderの共有はこの検証用subprocess内に限り、学習processは変更しない。
`examples/anima_clean_sampling_report.py`は保存済みPNGからmatrixと差分を作る。

```powershell
venv/Scripts/python.exe -X utf8 examples/anima_clean_sampling_probe.py --snapshot <SNAPSHOT_JSON> --prompts-manifest <PROMPT_MANIFEST_JSON> --companion <BASE_MODEL> --output <OUTPUT_ROOT> --check-only
venv/Scripts/python.exe -X utf8 examples/anima_clean_sampling_probe.py --snapshot <SNAPSHOT_JSON> --prompts-manifest <PROMPT_MANIFEST_JSON> --companion <BASE_MODEL> --output <OUTPUT_ROOT> --execute
venv/Scripts/python.exe -X utf8 examples/anima_clean_sampling_report.py --output <OUTPUT_ROOT> --rois <ROI_JSON>
```

snapshot JSONは`{"snapshot":"<CHECKPOINT>","step":129000}`。
prompt manifestは`temporary_sample_settings`（width、height、seed、guidance_scale、
prompts）と、それぞれに対応する`labels`（character、composition、label）を持つ。
ROI JSONはcase labelごとにface／clothing／backgroundの`[left,top,right,bottom]`を持つ。
各ROIは160×160。生データはローカルの
`outputs/audits/anima_clean_sampling_20261018/`に保存した。

全12latentはfinite。denoise時の検証processのpeak allocatedは7.896GiB。
初回decodeは検証process自身の14GiB上限に達したため、保存済みlatentを
別processで全12枚decodeし直した。最終PNGは全てTF32無効の同一設定。
decodeの上限は20GiB、実測peak allocatedは13.273GiB。
並行学習との競合があるため、所要時間を速度benchmarkには使わない。
学習APIは最終確認でもrunning、129324step、finite lossを返した。
学習設定、sample設定、backendのロード済み生成modelは変更していない。
両スクリプトの構文チェック・実import、CPU schedule検証とmatrix再描画は成功した。

## 保存した証跡

- `snapshot.json`：checkpointの固定方法。
- `report.json`：checkpoint／noise／text条件のhash、全sigma、
  prompt、有限性、共通軌道の一致、decode設定。
- `shared_noise.pt`、各条件の`.pt`／`.png`：同一noiseと最終state／画像。
- `matrix.png`、`matrix_full_resolution.png`、各detail matrix。
- `rois.json`、`differences.json`：全条件共通の領域と、40／160とのRGB差。
- `training_status_after.json`：並行学習がrunningであることのAPI応答。
- `training_status_final.json`、`sample_config_after.json`：最終stepと
  sample設定revision2／applied2／pending falseのAPI応答。
