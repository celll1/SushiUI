# SushiUI

SushiUI は、画像・動画・音楽の生成と編集をひとつの画面で扱えるローカル Web UI です。生成履歴の閲覧、データセット管理、モデルの学習と進捗確認も同じ UI から操作できます。

## 主な機能

- **画像**の生成、参照画像を使った生成、部分編集、画像の拡張・高解像度化
- **動画**の生成と、対応モデルでの映像・音声の同時生成
- **音楽**の生成と、対応モデルでの区間の再生成や曲の延長
- **学習**の設定、再開、サンプル生成、リアルタイムメトリクスの確認。対応モデルでは LoRA、フルパラメータ、タガー、VAE デコーダーの学習が可能
- **管理**画面でのモデル、LoRA、ControlNet、データセット、タグの整理と生成履歴の閲覧
- **メモリ最適化**のための attention backend の選択、block swap、CPU offload、量子化モデルの利用

## 対応モデル

画像・動画・音楽の対応モデルと、各モデルで利用できる生成・編集・学習機能は [Model facts](docs/guides/MODEL_FACTS.md) を参照してください。モデル構成やチェックポイント形式は [アーキテクチャ別リファレンス](docs/reference/architectures/README.md) に記載しています。

学習パラメータは [Training parameters guide](backend/core/training/TRAINING_PARAMS_GUIDE.md) を参照してください。

## セットアップ

現行ランチャーは Windows 向けです。Python、Node.js、対応する GPU ドライバと PyTorch/CUDA 環境を用意してください。必要な VRAM はモデル、解像度、量子化、offload、学習方式によって大きく異なるため、共通の最低値は設けていません。

1. リポジトリを取得します。
2. 使用する PyTorch/CUDA の組み合わせを環境に合わせて準備します。
3. ルートの `start.bat` を実行します。

`start.bat` は `venv` がなければ作成し、`backend/requirements.txt` と `frontend/package.json` の変更を検出して依存関係を更新した後、バックエンドとフロントエンドを起動します。

起動後の既定 URL:

- UI: `http://localhost:3000`
- API: `http://localhost:8000`

モデルファイルは配布物に含まれません。各モデルの提供元から取得し、その利用条件を確認したうえで UI から設定してください。

## API と自動化

REST API は `/api/v1` 以下にあり、仕様は [openapi.yaml](openapi.yaml) に同期されています。進捗は WebSocket で受信できます。直接 API を利用する場合は [API testing guide](docs/guides/API_TESTING.md) と [サンプルスクリプト](examples/api/) を参照してください。

## リポジトリ構成

```text
SushiUI/
├── backend/                 FastAPI、推論、モデル、学習
├── frontend/                Next.js UI
├── docs/                    設計、運用、アーキテクチャ資料
├── examples/api/            REST API の利用例
├── models/                  ローカルモデル置き場
├── lora/                    LoRA 置き場
├── controlnet/              ControlNet 置き場
├── training/                学習設定と成果物
├── outputs/                 生成出力
├── openapi.yaml             API 仕様
└── start.bat                Windows ランチャー
```

詳細なコード所有範囲は [Architecture map](docs/guides/ARCHITECTURE_MAP.md)、文書索引は [Documentation index](docs/README.md) を参照してください。

## ライセンスと第三者表示

SushiUI 独自のコードのプロジェクトライセンスは未設定です。同梱・派生した第三者コードの出典、ライセンス、著作権表示は [第三者コード台帳](docs/legal/THIRD_PARTY_PROVENANCE.md) と [ライセンス文書](docs/legal/licenses/) に記載しています。

ACE Music V1 Flash の提供元は [ACE Music](https://acemusic.ai) です。モデル重みの利用条件は第三者コード台帳に記載しています。

## 開発資料

- [Documentation index](docs/README.md)
- [Architecture map](docs/guides/ARCHITECTURE_MAP.md)
- [Model facts](docs/guides/MODEL_FACTS.md)
- [Request lifecycle](docs/guides/REQUEST_LIFECYCLE.md)
- [Training API reference](backend/core/training/API_REFERENCE.md)
- [Third-party provenance](docs/legal/THIRD_PARTY_PROVENANCE.md)

このプロジェクトは活発に開発中です。モデルごとの制約や既知の境界は、README の概略より上記の正本文書を優先してください。
