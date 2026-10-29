# 外部Text Encoderの同一性・ストア再利用

AnimaのFull／LoRA／ReLoRA checkpointは、学習で実際にロードした外部Qwen3の
識別情報を`component.te.reference`に保存する。生成と学習再開はこの参照を優先する。
TE本体は従来どおりfrozenであり、この変更でcheckpointへ同梱されるわけではない。

## 保存する情報とプライバシー

参照はschema version、TE種別、保存形式、完全SHA-256、byte数、および判明した場合の
公開HF repository／固定commit／repo内相対pathだけを持つ。単体ファイルではファイル名も
保存しない。ローカル絶対path、ユーザー名、環境ストアpath、token、URLは入れない。
不明な出所をファイル名から推測して公式repoとして記録しない。

実配置Qwen3で確認した参照は次の形になる。

```json
{
  "schema_version": 1,
  "component": "text_encoder",
  "te_type": "qwen3_06b",
  "format": "single_file",
  "sha256": "cd2a512003e2f9f3cd3c32a9c3573f820bb28c940f73c57b1ddaa983d9223eba",
  "size": 1192135096,
  "source": {
    "repo_id": "circlestone-labs/Anima",
    "revision": "e26179e4b23bcb3a9e91b4ad2961a76ab9644d43",
    "path": "split_files/text_encoders/qwen_3_06b_base.safetensors"
  }
}
```

この公開出所は[公式ファイル](https://huggingface.co/circlestone-labs/Anima/blob/e26179e4b23bcb3a9e91b4ad2961a76ab9644d43/split_files/text_encoders/qwen_3_06b_base.safetensors)の
チェックサムと実ファイルが一致した場合だけ付与する。未知の独自TEでは`source`を省略し、
hashとsizeで識別する。checkpoint由来のsourceは探索のヒントであり、downloadの許可ではない。
私有repo／認証情報を環境キャッシュから自動収集しない。

単体はserialized artifact全体のSHA-256。HF directoryは、完全なweight／shard indexと
config・tokenizer資産の相対名、size、SHA-256を整列したmanifestのSHA-256である。
単一weightとshard indexが共存する場合は、単一weightも全てmanifest／load中の変更検知へ含める。
固定defaultの自動借用では、同梱weightに未検証の別表現があれば拒否し、明示選択へ委ねる。
配置場所の移動に影響されず、tokenizerの変更も検出する。再packや別形式への変換まで
同一とみなすtensor正規化hashではない。別表現を使う場合は明示選択が必要になる。

## ロードと移動後の解決

1. 参照のschemaと許可fieldを検証する。ローカルlocator、可変HF revision、traversal、
   余分なfieldや壊れたJSONを拒否する。明示選択でも不正な参照自体は無視しない。
2. 明示TEが指定されていれば、AnimaのQwen3互換性を確認し、その選択を使う。
3. 自動の場合は環境の内容索引から同じhashを探す。見つかれば広い再探索を行わない。
4. 未登録なら、configured model roots、checkpoint／元baseのcompanion配置、
   ユーザー環境のストア、既存HF snapshot／content-addressed blobを探す。
   候補はヘッダーで互換性を確認してからhashを照合し、その場から借用する。
5. 一致しなければHTTP 400で明示選択を求める。別TEへの自動置換、暗黙のdownload、
   ランダム初期化での続行は行わない。参照解決の失敗は既存モデルの解放前に検出する。

登録rootの既知のcomponentフォルダーを調べる限定探索であり、全ドライブの再帰検索はしない。
移動先ではモデル保存場所を登録するか、Generateのモデル欄にあるAnima text encoder入力で
ローカルQwen3ファイル／完全なHF directoryを明示する。モデルが未ロードでも入力できる。
選択はモデルごとに保持し、成功した選択は環境ローカルのモデル復元設定へ保存する。
ローカルpathの保持先と、配布するcheckpointのmetadataは分離している。

明示選択は互換TEへの意図的な置換も許可する。元checkpointの参照を書き換えない。
そのモデルから新たに学習・保存する場合は、実際に使うTEのidentityを記録する。
LoRAの生成適用にも参照を検査し、ロード済みTEが異なれば明示選択を求める。
VAEだけの切替や失敗からの復元は、保持したTE pathを明示選択へ読み替えない。
選択意図のbooleanはローカル復元設定にも保存する。旧設定の明示TE pathは従来の意味を維持する。
学習継続は元の参照との一致を必要とし、LoRA resumeではbaseをロードする前に解決する。

## 索引と確認コスト

`cache_dir/component_content_index.json`は環境ローカルの索引であり、checkpointには入れない。
実pathとhashをここだけに対応付ける。初回はstreamでhashを計算し、次回は物理file ID、size、
mtime、変更時刻で失効を判定する。Windowsは`st_ctime`が作成時刻なので、別途ChangeTimeを読む。
読み取り中の変更を拒否し、モデルをロードした後にも同一性を再確認する。
排他lockとatomic replaceにより複数processの更新を直列化する。

この経路はモデルのtensor展開、forward、GPU確保を必要としない。既存のcomponent catalogの
ヘッダーhashは一覧・分類用であり、完全なweight一致の証明として使わない。
索引を消した場合は初回hashを再計算する。管理者による意図的な索引・file属性の改ざんを
防ぐ署名システムではない。

## 共通ストアの見直し

既存`te_store`のPiD用Gemmaも、HF cache・既存store・登録済みモデルのcomponentを
優先利用する。自動借用では形状だけでなく、公開された固定版のweight／config／tokenizerの
digestを確認する。SHA-256のLFS資産とGit blob SHA-1の通常資産を区別し、確認結果を索引へ
cacheする。explicit／環境変数／model-owned指定は従来の意図的な選択を保持する。

[既定配布repo](https://huggingface.co/Efficient-Large-Model/gemma-2-2b-it/tree/569d9809d0c8b6722d4d31b5a77a2ec7a400650a)には
単体版と分割版がある。新規取得は固定revisionの標準2-shardと必要資産だけを指定し、
両方のweight表現を保存しない。以前の重複ファイルや借用元を自動削除しない。
完成済みstoreが既定版と異なる場合も、勝手に上書きしない。
PiDのoptional captionerの取得失敗時は既存のnull-caption経路を維持する。
必須TEであるAnimaの不一致を、このoptional fallbackへ流さない。

## 所有関係と適用範囲

| 所有module | 共通／個別 | 理由 |
|---|---|---|
| `common/component_identity.py` | TE共通 | portable schema、完全hash、失効判定、索引、HF cache借用にarchitectureのtensor処理が不要 |
| `common/te_public_assets.py` | 共通store用の配布資産表 | 既定Gemmaの固定revision／digest／取得file集合を1か所で管理するため |
| `common/te_store.py` | 共通resolver | optional captionerの既存policyを維持し、他モデル配置をコピーせず借りるため |
| `anima/te_source.py` | Anima個別 | Qwen3-0.6Bの構造、companion配置、既知の公式artifact、必須TEの拒否条件が固有 |
| `anima_loader.py`／`ops/anima_ops.py` | 個別配線 | 実際のload結果を捕捉し、dtype変更前の元artifactを記録し、resumeのbase探索より参照を優先するため |
| Anima Full／LoRA adapter | 個別のsave hook | 各既存保存形式へ同じ共通schemaを追加し、必要な参照の欠落を握り潰さないため |
| ModelSelector／既存load API | 共通UI＋architecture gate | 未ロード状態から復旧できる入口を共通モデル欄に置き、他architectureに選択を漏らさないため |

この保存・解決契約を今回配線した学習architectureはAnimaである。全19 training handlerや
VAE／vision encoderを一律に移行したとは主張しない。Anima Controlは従来どおり未対応。
共通schema／索引は他TEの移行時に再利用できる。既存VAE／他architectureのlocator policyは
別の契約なので、この変更で暗黙に置き換えない。

既存checkpointには過去の実TEを証明する情報がないため、今回自動で書き換えない。
参照のないものは検査済みlegacy探索を維持し、新しい実装で保存する時点から記録する。
run185のcheckpoint・optimizer・設定を更新する操作も行わない。

CPU受入・実配置hash計測・検証境界は[監査](../audits/PORTABLE_TE_PROVENANCE_2026_10_28.md)、
着手時の方針は[計画](../plans/PORTABLE_TE_PROVENANCE.md)に記録する。

## CPUロードマップへの統合監査（2026-10-29）

既存のportable TEブランチを再利用し、component discovery snapshotとは分けて統合した。
由来不明のcheckpointの`source`は探索hintとしてのみ扱い、新checkpointへの再保存時は除外する。
Animaの既知の公開artifactと完全hashが一致するときだけ、固定公式locatorを改めて付与する。
型不正なmetadata/shard map、欠落shard/traversalを明示拒否し、読めない配置rootは他rootの探索を妨げない。
ロードの前後でfile属性集合も照合し、load中にbytes/mtimeを戻す変更も検出する。
元loader例外は保持する。warm索引はpayload再読取と同じJSONの再書込を省略する。
数値forwardや重み変換を共通化する変更ではない。

当日のCPU236＋6 subtests、frontend112件、型/分離build成功。実TEの新規GPUロードは行っていない。
前日の実hash計測は歴史的証拠として維持し、当日の合成計測とは区別する。
詳細は[統合監査](../audits/CPU_IMPROVEMENTS_2026_10_29.md#m3g02--portable-teの再利用と統合監査)。
