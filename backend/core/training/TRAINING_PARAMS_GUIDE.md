# トレーニングパラメータ改修ガイド

このドキュメントはトレーニングパラメータ（training config / dataset config）を追加・変更・削除する際に**どのファイルのどこを編集すべきか**を示すリファレンスです。

## パラメータの2分類

### 共通局所latent refiner（experimental）

run-levelの`latent_refiner`（inherit/attach）、`latent_refiner_profile`、`latent_refiner_width`、
`latent_refiner_resize_policy`（preserve/truncate）、
`latent_refiner_training_mode`（joint/refiner_only/base_only）、`latent_refiner_lr_factor`を使う。
Animaのv2 full-passthrough Full FTと、MOSS Full FTに対応する。MOSSは`bundle_vae=true`を要し、target-native paired swapと復元格子U-Net/parent/hybridに対応する。
MOSS LoRA/ReLoRA/Controlはresident floating DiTで保存済み枝を`inherit`し、`base_only`で凍結したまま入力勾配を伝播できる。
省略modeは`base_only`へ解決し、明示joint/refiner_only、枝の新設・幅変更・削除、packed DiTとstreamingは拒否する。
保存したmanifest・重みhashを通常resumeと生成で照合する。詳細は[凍結枝adapter受入](../../../docs/audits/MOSS_IMAGE_FROZEN_REFINER_ADAPTER_2026_10.md)。
MOSSの[受入範囲](../../../docs/audits/MOSS_IMAGE_LOCAL_REFINER_GRID_2026_10.md)を参照する。profileは
`image_p2_l4`（任意幅）と旧presetの`image_p2_k128_l4` / `image_p2_k256_l4`。
幅0は保存値を継承し、初回attachだけpresetを使う。正整数はoverrideする。奇数・target channel未満の低rank幅も指定できる。
停止境界から拡張でき、縮小はtruncateを明示する。幅変更時は枝momentsだけをリセットして
設定済みwarmupを適用し、本体momentsとscheduler位置を保持する。defaultは`api/param_defaults.py`が所有する。
inheritでは保存構造を保持し、初回attachは明示profileとpending勾配のないoptimizer境界を要する。
[共通契約](../../../docs/decisions/LOCAL_LATENT_REFINER_DESIGN.md)と
[検証範囲](../../../docs/audits/LOCAL_LATENT_REFINER_IMPLEMENTATION.md)を参照する。

トレーニングパラメータは構造的に2種類に分かれます。追加する前にどちらに属するか判断してください。

| 種類 | スコープ | YAML上の位置 | 例 |
|------|---------|-------------|-----|
| **Top-level（run-level）** | トレーニング実行全体で1つ | `config.process[0].train` などのトップレベル | `learning_rate`, `optimizer`, `batch_size`, `blocks_to_swap` |
| **Dataset-level** | 各データセットごとに個別 | `config.process[0].datasets[N]` 内 | `caption_types`, `ve_reconstruction_mode` |

---

## Case A: Dataset-level パラメータの追加

**編集箇所は3ヶ所のみ。** それ以外は`dataset_params.py`の一元管理により自動伝播します。

### 1. `backend/api/routes.py` — `DatasetConfigItem` Pydanticモデル

API契約の定義（バリデーションとOpenAPIスキーマ生成に必要）。

```python
class DatasetConfigItem(BaseModel):
    dataset_id: int
    caption_types: List[str] = []
    filters: Dict[str, Any] = {}
    ve_reconstruction_mode: Optional[bool] = False
    your_new_param: Optional[bool] = False  # ← 追加
```

### 2. `backend/core/training/dataset_params.py` — `DATASET_LEVEL_PARAMS`

ここに1行追加すれば、routes.py / training_config.py / train_runner.py の全伝播経路に自動反映されます。

```python
DATASET_LEVEL_PARAMS: Dict[str, Any] = {
    "caption_types": [],
    "ve_reconstruction_mode": False,
    "your_new_param": False,  # ← 追加（キー名とデフォルト値）
}
```

**注意**: デフォルト値はYAML書き込み時の省略判定に使われます。`extract_dataset_params()`はデフォルトと等しい値をYAMLから除外します。

### 3. 消費ポイント — `base_trainer.py` などの実装箇所

実際に該当パラメータを使うコードを追加します。この箇所はパラメータごとに意味が違うため自動化されていません。

現在の`ve_reconstruction_mode`は以下で消費されています（参考）:
- `backend/core/training/train_runner.py` L1010-1030: `item["_ve_reconstruction_mode"]` にフラグ注入
- `backend/core/training/base_trainer.py` L6900-6930: bucketing時の処理
- `backend/core/training/base_trainer.py` L8220付近: トレーニングステップでの挙動変更

### 4. フロントエンド（UIを出す場合）

- `frontend/src/components/training/TrainingConfig.tsx`
  - `DatasetConfig` インターフェース: フィールド追加
  - `datasetConfigs` mapping内のUI要素追加（チェックボックス/入力欄）
- `frontend/src/utils/api.ts`
  - `DatasetConfigItem` インターフェース: フィールド追加

### ❌ 触ってはいけない箇所（自動で処理される）

以下は`dataset_params.py`の関数経由で自動伝播するため、**手動で追加してはいけません**:

| ファイル | 箇所 | 使用関数 |
|---------|------|---------|
| `routes.py` L4640付近 create_training_run | yaml_config構築 | `extract_dataset_params()` |
| `routes.py` L5350付近 update_training_run | yaml_config構築 | `extract_dataset_params()` |
| `routes.py` L5190付近 get_training_run_params | YAML読み戻し | `read_dataset_params()` |
| `training_config.py` L200付近 `generate_lora_config()` | dataset_entry構築 | `extract_dataset_params()` |
| `training_config.py` L820付近 `generate_full_finetune_config()` | dataset_entry構築 | `extract_dataset_params()` |
| `training_config.py` L1086付近 `generate_controlnet_config()` | dataset_entry構築 | `extract_dataset_params()` |
| `train_runner.py` L942付近 | YAML→ds_config構築 | `read_dataset_params()` |
| `train_runner.py` L1009付近 | ds_config読み取り | `read_dataset_params()` |
| `train_runner.py` L1101付近 | ds_config読み取り（epoch reload用） | `read_dataset_params()` |

---

## Case B: Top-level パラメータの追加

Top-levelパラメータも**Pydanticモデル(`TrainingRunCreateRequest`)を単一の真実の情報源(SSoT)**として一元管理されています。

### バックエンドの編集箇所（最小2箇所）

#### 1. `backend/api/routes.py` — `TrainingRunCreateRequest` Pydanticモデル（必須）
SSoTです。フィールドを追加するだけで以下が自動的に処理されます:
- `create_training_run` / `update_training_run`: `request.model_dump()`経由でgeneratorに渡る
- `get_training_run_params`: `_extract_request_params_from_yaml()`が`model_fields`を走査して自動抽出

```python
class TrainingRunCreateRequest(BaseModel):
    # ... 既存のフィールド
    your_new_param: int = 10  # ← この1行で完結
```

#### 2. 実際の使用箇所（trainer / adapter）
- `backend/core/training/base_trainer.py` または対応するtrainerクラス
- 必要に応じて `backend/core/training/adapters/*.py`

`_build_train_section()`ヘルパーが自動でYAMLに書き込みます（フィールド名がそのままYAMLキーになる場合）。trainer側で `self.config.get("your_new_param", 10)` のように消費してください。

### 特殊なYAML配置が必要な場合

新パラメータが`process_config.train`セクション以外（`dtype`, `save`, `sample`, `network`等）に保存されるべき場合、追加で2箇所:

#### 3a. `backend/core/training/training_config.py` の `_build_train_section()`
新しいセクションへの書き込み処理を追加（例: `sample`セクションに保存する場合は対応するgeneratorの`sample`辞書に追加）。

#### 3b. `backend/api/routes.py` の `_YAML_FIELD_LOCATIONS`
YAML位置を明示することで読み戻しが自動化されます:
```python
_YAML_FIELD_LOCATIONS = {
    # ...
    "your_new_param": ("sample", "your_yaml_key"),  # sample.your_yaml_key
}
```

### フロントエンド（UIを追加する場合）
- `frontend/src/utils/api.ts` の `TrainingRunCreateRequest` インターフェース: フィールド追加
- `frontend/src/components/training/TrainingConfig.tsx`:
  - `useState` 宣言を追加（既存のグループに併記）
  - UI入力欄を追加
  - **`getRequestData()` ヘルパー** に1行追加（送信時の値マッピング）
  - **`applyParamsToState()` ヘルパー** に1行追加（Edit Config復元時のsetter）

`getRequestData()`/`applyParamsToState()` は同じ場所（loadTrainingRunParamsの直前）に並んでいるので、追加忘れが視覚的に検出しやすい構造になっています。`handleSubmit`/`loadTrainingRunParams`本体は変更不要です。

### ❌ 触ってはいけない箇所（自動処理される）

| ファイル | 関数 | 自動処理の理由 |
|---------|------|---------------|
| `routes.py` create_training_run | `request.model_dump()`で全Pydanticフィールドが流れる | params_dict 経由 |
| `routes.py` update_training_run | 同上 | 同上 |
| `routes.py` get_training_run_params | `_extract_request_params_from_yaml()`がmodel_fieldsを走査 | スキーマ駆動 |
| `training_config.py` `generate_*_config` | `_build_train_section()`が共通dict処理 | LoRA/Full FT/ControlNet全て同じヘルパー |

### Top-level改修時の典型的なミスパターン（旧版・現在は防止済み）

| 旧ミスパターン | 現在の状態 |
|-----|---------|
| 4つのgenerate_*_config関数のうち1つに追加忘れ | ✅ `_build_train_section()`で一元化 |
| `handleSubmit`の`requestData`に追加忘れ | ✅ `getRequestData()`に集約 |
| `get_training_run_params`の読み戻し追加忘れ | ✅ Pydanticスキーマ駆動 |
| `loadTrainingRunParams`のsetter追加忘れ | ✅ `applyParamsToState()`に集約 |
| Pydanticモデルに追加忘れ | ⚠️ 手動だがSSoTなので一目瞭然 |

---

## 改修前・改修後のセルフチェック

### Dataset-levelパラメータの場合
- [ ] `DatasetConfigItem` (routes.py) にフィールド追加
- [ ] `DATASET_LEVEL_PARAMS` (dataset_params.py) に1行追加
- [ ] 消費ポイントで`item["_your_flag"]`注入 or 使用ロジック追加
- [ ] （必要なら）フロントエンドUI追加
- [ ] 新規ランを作成→YAMLファイルに値が書き込まれているか確認
- [ ] Edit Config→保存→再度開いて値保持を確認
- [ ] `py_compile` で全変更ファイルの構文チェック

### Top-levelパラメータの場合
- [ ] `TrainingRunCreateRequest` (routes.py) にフィールド追加
- [ ] `create_training_run` でパラメータ受け取り→`generate_*_config`に渡す
- [ ] `update_training_run` でパラメータ受け取り→YAML更新
- [ ] `get_training_run_params` でYAMLから読み戻し
- [ ] **4つの`generate_*_config`関数すべてで処理**（最頻出ミス）
- [ ] `train_runner.py` / `base_trainer.py` で実装
- [ ] （必要なら）DBマイグレーション
- [ ] フロントエンドtype, state, UI, requestData, 読み戻し
- [ ] 新規ラン作成→YAMLファイル→実行→Edit Config→保存 の一連フローを検証
- [ ] `py_compile` で全変更ファイルの構文チェック

---

## `network` ブロック: アダプタ代数パラメータ

LoRAランのYAMLは `config.process[0].network` にアダプタ代数を書き出します
（`training_config.py` の `generate_lora_config`）。`_YAML_FIELD_LOCATIONS` で
`("network",)` と宣言されているため、読み戻しは自動です。

```yaml
network:
  type: lora            # generate_relora_config は type だけを "relora" に書き換える
  adapter_algorithm: lora   # lora | loha | lokr
  weight_decompose: false   # DoRA/DoHa/DoKr（targetごとの dora_scale）
  linear: 16                # lora_rank
  linear_alpha: 16          # lora_alpha
  lora_dtype: fp32
  adapter_config: {}        # 代数ごとのオプション
```

| キー | デフォルト（`param_defaults.py` の `TRAINING_DEFAULTS`） | 説明 |
|---|---|---|
| `adapter_algorithm` | `"lora"` | ブランチの代数。`lora` / `loha` / `lokr` 以外は名前を挙げて拒否される |
| `weight_decompose` | `False` | 代数の上に `dora_scale` を1本追加（DoRA/DoHa/DoKr） |
| `adapter_config` | `{}` | 代数固有のオプション。**API専用で、UIに入力欄はありません**（プリセットの保存・復元経路のみ） |

キーが1つも無い旧YAMLは「重み分解なしの通常LoRA」に正規化されます
（`adapters/base_adapter.py` の `TrainingAdapterSpec`）。通常LoRAの
チェックポイントは従来とバイト一致で、`sushi.adapter.*` メタデータは
非通常の代数のときだけ書かれます。

`adapter_config` のオプション（`core/adapters/layers.py` の
`FRESH_BRANCH_OPTIONS`）:

- `lora`: なし
- `loha`: `use_scalar` のみ。ただし `use_scalar` レイヤは**学習できません**
  （保存時に `scalar` が第1因子へ畳み込まれ、読み側は `scalar := 1` を強制する
  ため、resumeすると別のレイヤになる）。実質的に指定できるものはありません
- `lokr`: `factor`（両次元に適用されるKronecker分解、`-1` で自動）と
  `decompose_both`（`w1` も低ランク化、`lora_rank > 0` が必要）

**どのアーキテクチャがどの組み合わせを学習できるか**は
`backend/core/adapters/capability.py` の `TRAINABLE_ADAPTER_PAIRS` だけが決めます。
同ファイルの生成側テーブル（`ENABLED_ADAPTER_PAIRS`）とは**別のテーブル**で、
ロード・生成はできるが学習はできないアーキテクチャがあります。
アーキテクチャ別の一覧は `docs/guides/MODEL_FACTS.md`（Adapter families per
architecture）を参照してください（ここには複製しません）。設計上の背景は
`docs/guides/LYCORIS_ADAPTER_DESIGN.md`。

拒否されるケース（`train_runner.py` の `_assert_adapter_algebra_contract` が
モデルロード前に検査。`lora_trainer.py` の `require_trainable_algebra` は
プリフライトを通らなかった呼び出し元向けのバックストップ）:

1. その代数が持たない `adapter_config` キー。通常LoRAランに残った `factor` も
   （誰も読まないにもかかわらず）名前を挙げて拒否されます
2. `network.type != "lora"` との併用。ReLoRAのmerge/再初期化とoptimizerリセットは
   通常の低ランクブランチにしか定義がないため、非通常代数は通常LoRA専用です
3. 検出されたアーキテクチャの学習行に無い組み合わせ（そのアーキテクチャ固有の
   理由文が返る）
4. 非通常代数 + `blocks_to_swap > 0`。block offloaderはクラス名が `Linear` で
   終わるモジュールを動かすもので、LyCORIS系の因子や `dora_scale` は素の
   Parameterのためswapから見えません。`blocks_to_swap: 0` にするか通常LoRAへ
5. `weight_decompose` + `fp8_base_dtype`。重み分解ブランチは毎forwardでベース
   重みの方向とノルムを読むが、この設定はアダプタ注入前にベースを量子化する

---

## 参考: 関連ファイル一覧

### バックエンド
- `backend/core/training/dataset_params.py` — dataset-level一元管理（新しいdataset-levelパラメータはここに追加）
- `backend/core/training/training_config.py` — YAML生成ロジック（4つの`generate_*_config`関数）
- `backend/core/training/train_runner.py` — サブプロセスでのトレーニング実行
- `backend/core/training/base_trainer.py` — トレーニングロジック本体
- `backend/core/training/adapters/*.py` — モデルアーキテクチャごとの差分
- `backend/api/routes.py` — API エンドポイント、Pydanticモデル

### フロントエンド
- `frontend/src/components/training/TrainingConfig.tsx` — トレーニング設定UI
- `frontend/src/utils/api.ts` — APIクライアント・型定義

---

## 将来的な改善案

Top-levelパラメータにもdataset_params.pyと同様の一元管理（`TRAINING_RUN_PARAMS`辞書）を導入すべきです。ただしPydanticモデルとの二重定義を避けるため、Pydanticモデルから自動抽出する仕組みが望ましいです。現状は手動管理のため、**特にTop-levelパラメータ追加時はチェックリストを必ず実行してください**。

## MOSS outpaint Control

`training_method=controlnet`、`controlnet_type=lllite`、`conditioning_mode=outpaint`で、各学習画像からcrop条件を生成する。ペア参照画像は不要。Resize、crop augmentation無効、ディスクlatent cacheなしを維持する。
既存の12個の`outpaint_*`設定（crop面積、edge/corner確率、mask channel、feather範囲、known weight、seam boost/ring/gradient、loss normalize）に対応する。
損失は2×2パッキングを戻した実VAE格子で計算する。差し替えVAEの圧縮率にも追従する。継続時は全12設定と格子ポリシーが一致する必要がある。
CPU検証・GPU未検証の境界は[監査表](../../../docs/audits/MOSS_IMAGE_OUTPAINT_CONTROL_TRAINING_2026_10.md)を参照する。

## MOSS refiner と REPA / NAG

MOSS Full FTのlocal refinerは、joint/base_onlyモードでpixel REPAを併用できる。refiner_onlyではbackbone特徴からrefinerへ勾配が届かないため拒否する。NAGは生成・scheduled/manual previewに対応し、学習forwardへの指定は拒否する。
MOSSの共有学習ディスパッチにREPA画素の欠落があったため修正した。修正前のREPA optimizer/runtime状態は、目的関数が異なるため厳密な継続として受け入れない。REPA無効のruntime契約は変わらない。[受入範囲](../../../docs/audits/MOSS_IMAGE_REFINER_REPA_NAG_2026_10.md)を参照する。


## MOSS ControlとQwen TEアダプターの同時学習

MOSS native Controlでは`train_text_encoder=true`によりQwen言語層のアダプターも学習できる。`lora_rank`/`lora_alpha`/`lora_dtype`/`adapter_algorithm`/`weight_decompose`/`adapter_config`はTE側に適用し、Control本体は従来のnative構造を維持する。`text_encoder_lr`はControl本体の`unet_lr`と独立する。TE特徴はlive encodeとなり、vision/embeddings/normsとDiT/VAEは凍結する。

保存物はControlとTEを含む単一のatomic safetensors。生成ではTEをglobal・strength1で自動適用する。Controlの区間・ブロック重みはControl残差だけに作用する。TEを変更する場合は同じartifactを`loras`に指定し、既存の強度・区間・`apply_to_text_encoder`で明示上書きする。明示指定がある場合は自動追加しない。同じControlを複数回使っても自動TE追加は一度だけ。

CPUでの受入範囲とGPU未検証部分は[監査表](../../../docs/audits/MOSS_IMAGE_CONTROL_TEXT_2026_10.md)を参照する。Full/ReLoRAのTE所有は下記を参照。


MOSS Controlのfresh warmstartでは、`train_text_encoder=false`のまま初期化artifact内のTEを凍結継承できる。TEをoptimizerから除外し、元のTE重みを変更せず同じControlファイルに再保存する。テキストの全4モード（onthefly/swap/cpu_prefetch/pre_encoded_cache）に対応し、TE payload・ベース/トークナイザー・長さ/精度設定からキャッシュを分離する。Control残差だけを更新しても同じTEキャッシュを再利用する。

exact resumeは保存時のtrainable/frozen所有権を維持する。完結したcheckpointがあれば、削除済みの初期化artifactを読み直さない。学習対象を変える場合はfresh warmstartを使う。[凍結継承の受入範囲](../../../docs/audits/MOSS_IMAGE_CONTROL_FROZEN_TEXT_2026_10.md)を参照する。


## MOSS ReLoRAとQwen TE学習

`train_text_encoder=true`でTE単独またはDiT/captionとの同時ReLoRAを選べる。通常LoRAのみ、所有対象の浮動小数点ベース・LoRAはFP32、mixed precision無効、GAS1が必要。Qwen/DiTのConvRot所有対象は`full_finetune_dequantize_int8_base=true`で明示的にFP32へ展開できる。無指定時は事前検査で拒否する。TE単独ならDiTのpacked/equipped U-Netを凍結したまま使える。Hybrid DiT自体のReLoRAは未対応。

推論用artifactは全merge分とlive branchを結合して元ベースへ適用する。マージ後の継続には同じベース・トークナイザー・所有範囲・merge recipeと`.moss-resume` companionが必要。通常LoRAとしてのexact resumeや所有対象の変更は拒否する。ReLoRAの5設定はAPI取得・編集でも維持する。[CPU受入範囲](../../../docs/audits/MOSS_IMAGE_RELORA_TEXT_2026_10.md)を参照する。GPU/品質検証は保留。


## MOSS FullとQwen言語モデル学習

Fullでは`train_text_encoder=true`によりQwen言語モデル全体（埋め込み・normを含む）を学習する。vision塔は凍結し、TE単独またはDiT/captionとの同時学習と独立`text_encoder_lr`に対応する。所有するConvRot重みは`full_finetune_dequantize_int8_base=true`で明示的に浮動小数点へ展開する。TE単独では未所有のpacked DiTを保持できる。

更新したQwenはFull checkpoint内へ保存し、大きい場合は共通shard writerで分割する。元のQwen重みは復元時に不要だが、記録したtokenizerは必要。TEの上書きやtokenizer変更、exact resumeでの所有範囲変更は拒否する。fresh Full warmstartでTEを凍結する場合もTEを再保存し、conditioner固有のキャッシュキーを使う。CPUのsafetensors配置に起因する丸め差を抑えるため、この経路では必要な重みの配置を揃える。[受入範囲](../../../docs/audits/MOSS_IMAGE_FULL_TEXT_2026_10.md)を参照する。GPU・公式重み学習と品質の検証は保留。


## MOSS packed ReLoRAの明示展開

既存`full_finetune_dequantize_int8_base`はMOSS ReLoRAでも利用できる。API既定値falseは維持し、DiT/caption/Qwenの所有層だけをFP32へ展開する。weights・training・LoRAの各dtypeはFP32、mixed precision無効、GAS1が必要。元の量子化誤差は残り、メモリ消費は増える。

展開した所有層と、勾配経路上で復元重みを使う凍結層を別々に記録する。凍結層の重みはpackedのまま保持する。所有TEが既に浮動小数点で下流DiTだけpackedの場合も、展開なしでこの演算契約を自動記録する。推論では同じartifactの非ゼロbranchが有効な間だけ、記録層を復元重みで計算する。強度0・区間外・解除後は元のpacked演算へ戻す。生成metadataにもこの契約を記録する。元packedベース・tokenizer・所有範囲・展開/merge recipeとexact companionを揃えて再開する。[受入範囲](../../../docs/audits/MOSS_IMAGE_RELORA_MATERIALIZATION_2026_10.md)を参照する。公式重みGPUのメモリ・性能・品質検証は保留。


## MOSS Full QwenとEMA

`use_ema`を有効にすると、optimizerが所有するQwen言語パラメーターと、選択したDiT/captionパラメーターをFP32 shadowで平均する。vision/VAEなどの凍結パラメーターは対象外。`ema_decay`と`ema_update_every`に従い、適用時のdecayは`ema_decay ** ema_update_every`になる。`ema_device=cpu`をCPU検証した。CUDA shadowのメモリ・性能は未検証。

通常のlive checkpointとoptimizerに加え、別名のEMA checkpointを保存する。Fullでは更新したQwenも埋め込み、分割保存・読込にも対応する。BF16出力はFP32 shadowをBF16へ丸める。通常の学習プレビューはlive重みを使用し、EMA重みやカウンターを変更しない。

継続時はlive checkpointと専用`*_ema_state.pt`を使う。EMA適用の間に中断してもoptimizer-stepカウンターを復元して適用時点を保つ。`latest`はEMA平均checkpointをliveとして選ばない。状態が存在しない場合などの既存reset方針は維持し、同一設定・状態の継続をCPUで受け入れた。[受入範囲](../../../docs/audits/MOSS_IMAGE_FULL_TEXT_EMA_2026_10.md)を参照する。


## MOSS native partition training

既存の `dit_partition_training_enabled`、`dit_partition_mode`（fixed/token_threshold）、`dit_partition_fixed_count`（2/4）、`dit_partition_full_frame_max_tokens`、`dit_partition_halo_tokens`、split_ratio_min/max、seed、profileと`dit_partition_gradient_checkpointing_blocks`を使用する。MOSSのtoken数はouter 2×2 pack後のH×W。MOSSのみodd haloを許し、legacy qwen_partition_*はcanonicalへ正規化する。明示的な矛盾は拒否する。

non-reentrant tile replayにより入力checkpointを保持し、通常のautograd/parameter hookを維持する。core予測・REPA特徴を全体へ組み立て、guidance、再構成、SNR/Energy、crop decode、outpaintの全体目的関数を使用する。tile replayは分割方式自体の処理で、global checkpoint switchは各DiT blockのcheckpoint数を制御する。tile内のcaptionもjoint attentionで更新されるため、full-frame attentionと同値ではない。

native LoRA/Full/ReLoRA、caption/Qwen、paired/outpaint Controlが対象。4分割は両軸2 packed token以上を必要とし、thresholdモードでは最小格子に応じて分割数を調整する。native-grid residual/gated/hybrid U-Netは累積downsamplingにcoreとhaloを整列して対応。parent grid、codec alignment/refiner、depth transforms、Block Swap併用は拒否する。global summariesはnative Full/LoRA/FP32 ReLoRA/Controlで対応。full-frame preview/generationは従来経路を維持する。CPU検証と未確認事項は[partition監査](../../../docs/audits/MOSS_IMAGE_PARTITION_TRAINING_2026_10.md)を参照する。


## MOSS σ依存CFG-null選択

`qwen_cfg_null_sigma_schedule=true`は、共通乱数でguided lossを確率`p(σ)`、通常MSE＋empty captionを`(1-p)*cfg_uncond_drop_rate`、通常MSE＋positive captionを残りの確率で選ぶ。activeなstochastic guidanceと正のCFG-null率が必要。MNT>1では`cfg_uncond_drop_per_mnt=true`が必要で、MNT=1ではfalseも許す。MNT=1もσ選択後にnull条件を反映し、学習中のQwenは選んだcaptionから再エンコードする。保存したruntime／ReLoRA companion recipeはσスケジュール設定を固定する。CPU受入範囲とGPU未確認事項は[σ-null監査](../../../docs/audits/MOSS_IMAGE_SIGMA_NULL_2026_10.md)を参照する。


## MOSS Full-KV Query分割

`qwen_full_kv_query_chunk_tokens`はMOSSのcaption bridgeとjoint blockのquery行を分割する。0は従来のdense dispatch。Q/K正規化とRoPEの後に分割し、各queryはそのstreamの全K/Vを参照する。partition併用時の全K/Vはtile内のimage/captionを意味し、tile間attentionを復元するものではない。NAGは分割出力を結合してから適用する。正の設定はruntime／ReLoRA companion recipeへ保存する。CPUで出力・勾配・再開を確認し、GPUのVRAM・速度効果は未確認。[監査記録](../../../docs/audits/MOSS_IMAGE_QUERY_CHUNKS_2026_10.md)を参照する。


## MOSS native Fullのglobal summaries

`dit_partition_global_adapter_enabled`を有効にすると、FullのDiT学習へ`dit_partition_global_rank`／`dit_partition_global_tokens`のsummary分岐を追加する。legacy `qwen_partition_global_*`も使用可能。元の全noisy packed canvasからK/Vを作り、tileのqueryへ低ランク残差を渡す。入力は現在のnoisy latentで、clean latentやteacher出力は使用しない。

native partition trainingと`train_unet=true`が必要。masterと保存済みsummary重みはFP32を維持し、単体／分割Full checkpoint、生成、ConvRot再出力で復元する。生成はfull-frameでも分岐を適用し、receiptに宣言と実適用の有無を残す。保存済み分岐を無効化した学習やrank/token変更は拒否する。Control版は下記の専用artifact経路で対応。 GPU性能・品質と残りの組合せは未受入。[Full監査](../../../docs/audits/MOSS_IMAGE_PARTITION_GLOBAL_FULL_2026_10.md)を参照する。


## MOSS LoRAのglobal-summary payload

native LoRA/LoHa/LoKrとfloating DoRAでもglobal summariesを学習できる。summaryは低ランク因子の差分でなく、FP32の全パラメーターpayloadとしてDiT LRで学習・保存する。元summaryの識別子（元に分岐がなければ`none`）を固定し、生成は元summaryへ`strength × (学習後summary − 元summary)`を加える。同一sourceに対する複数payloadもこの元分岐との差分を合算する。

UNet適用フラグ、step window、`unet_layer_weights.moss_partition_global_adapter`に追従し、強度0では分岐を適用しない。破損・source不一致は適用前に拒否し、解除・キャンセル・モデル置換では所有した分岐だけを除去する。既存global-summary付きFullモデルからの学習・再開にも対応。FP32 ReLoRA版は対応済みで、Control版は専用artifact経路で対応。[LoRA監査](../../../docs/audits/MOSS_IMAGE_PARTITION_GLOBAL_LORA_2026_10.md)を参照する。

FP32 ReLoRAでもsummaryを学習可能。Linear LoRAのマージ・再初期化・optimizer pruning中もsummaryの重みとoptimizer状態は維持する。累積推論artifactには完全FP32 summaryを保存し、厳密再開用companionはsummaryのsource／形状と実行設定を固定する。既存のFP32・ConvRot明示materialization・GAS・companion条件は継続する。[ReLoRA監査](../../../docs/audits/MOSS_IMAGE_PARTITION_GLOBAL_RELORA_2026_10.md)。

Controlでもpartition trainingのglobal summaryを所有できる。ベースDiTは凍結し、summaryのみControl optimizerへ登録する。FP32 summaryと元分岐の識別子はControl/Qwen重みと同一artifactへ保存。生成は元モデルへ重みを追加せず、Control強度・半開区間・空間ゲート・`layer_weights.GLOBAL`で出力差分を適用する。旧Controlからsummary追加、学習／凍結Qwen同梱warmstart・元artifact不要の再開も対応。[Control summary監査](../../../docs/audits/MOSS_IMAGE_PARTITION_GLOBAL_CONTROL_2026_10.md)。

MOSSのnative-grid U-Net partitionはglobal summariesを含むFull／LoRA／ReLoRA／Controlに対応。haloは要求幅以上へ外向きに整列し、粗格子RoPEも全体座標を維持する。REPAはtapの実格子へcoreを連結する。固定2分割は少なくとも片軸、4分割は両軸に2 aligned cell以上が必要。thresholdモードでは不足時にfull-frameへ戻る。学習再開はtopology・整列幅・分割設定を固定する。[U-Net partition監査](../../../docs/audits/MOSS_IMAGE_UNET_PARTITION_2026_10.md)。

hybridでは共有の畳み込み／補間context半径を満たすhaloへ拡張してから整列する。receiptに要求幅と実幅を残し、再開recipeにも固定する。既定U-Net presetはモデルheaderから事前解決できる。

### MOSS Control pretrained weights

`controlnet_pretrained_path` supplies compatible weights for a new Control run;
`resume_from_checkpoint` supplies that run's continuation. For a decoder-rebound
Control, select its matching decoder-rebound model and retain the original
rank/channels/input-mode and optional Qwen/global ownership. The source optimizer
and position are not loaded. New checkpoints retain `moss_control_initialization`
provenance and can resume after the seed is removed. Raw converted artifacts
cannot be renamed into resumable bundles. See
[CPU acceptance](../../../docs/audits/MOSS_IMAGE_CONTROL_INITIALIZATION_2026_10.md).

## Anima Full FT experiments

The opt-in `anima_mlp_constraint_*`, `anima_cfg_penalty_*` and
`anima_input_jitter_*` settings default off. They require an immutable starting
checkpoint and persist their objective/reference identity across resume.
CFG pairing and input jitter support native Anima partition training, including
Hybrid U-Net/CNN and global summaries. Pair selection and input mixing are shared
across all regions; the CFG cap uses full-canvas RMS. Shared inputs use one direct
full-canvas objective; distinct inputs use a detached survey and region gradient
replay before one delayed optimizer update. Admission uses the actual paired rows,
and retries reuse the same private pair/jitter draws.
See [Anima Full FT experiments](../../../docs/guides/ANIMA_FULLFT_EXPERIMENTS.md)
for the formulas, paired-flow controls, supported optimizer paths and unverified
quality/GPU gates. These are independent training comparisons, not inference CFG
options or automatically recommended run settings.

## Anima stagewise partition execution

Anima Full training can opt into `anima_partition_execution: stagewise` for a
single native 2x2 hybrid middle region. It requires partition training, zero
halo and native model execution (whole-model compile off); pointwise fusion
remains available. Fine entries are retained per tile, the middle is global,
and fine exits backpropagate before one shared optimizer update. The saved
architecture bypasses legacy global summaries and learned position branches.
`anima_stagewise_position_scale` controls parameter-free fixed positions in
training and generation; zero is the unchanged-position control. Existing
stagewise checkpoints keep their saved coefficient. See
[CPU acceptance and remaining gates](../../../docs/audits/ANIMA_STAGEWISE_G1_20261107.md).

## Anima training previews

`anima_sample_timestep_shift` controls only step0, periodic and on-demand sampling.
Its central default3.0 matches upstream inference; it is not a training timestep
sampling rule. See [contract](../../../docs/guides/ANIMA_SAMPLING_SHIFT.md).

## Concept history priority and caption matching

The nested `concept_batch_order` recipe adds `exposure_priority` (off, least_total,
least_mean), `caption_match_mode` (word, script_aware) and `caption_auto_discover`.
All defaults come from `TRAINING_DEFAULTS`. History priority changes ordering only;
remaining-data rebase and mid-epoch packing migration remain unavailable with it.
See [the specification](../../../docs/guides/CONCEPT_HISTORY_PRIORITY.md) for per-image
history coverage, names/aliases, restoration and CPU/GPU acceptance boundaries.
