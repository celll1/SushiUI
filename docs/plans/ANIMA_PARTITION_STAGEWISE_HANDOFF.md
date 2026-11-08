# Anima 段別分割 実装引き継ぎ（G1 以降）

作成 2026年11月7日。引き継ぎ先は Codex。対象は [段別分割設計書](../guides/ANIMA_PARTITION_STAGEWISE_DESIGN.md) の G1 以降の実装と検証である。設計の根拠・数値・合格条件は設計書が正本で、本書は作業の前提・入口・禁止事項をまとめる。

## 1. 現在の状態

- **本番 run:** オーナーが学習を停止した。step 約251594以降の現行分割学習が、非分割生成に見切れを生んだためである（設計書 2.2）。現在の最新 checkpoint は step 289001 で、見切れの傾向を含む。
- **実装:** G1の実装・CPU検証は完了した。G0の修正版比較画像とG2の実測が揃い始めている。現在の結果と残る条件は [G2監査](../audits/ANIMA_STAGEWISE_G2_20261108.md) を参照する。
- **halo 方針:** 共有関数 `resolved_partition_halo(configured, codec_radius=...)` は、設定 halo と codec 半径だけを返す（`9ee145c53`）。CNN 全段の累積（`convolution_halo()`）は表示用の診断値である。
- **学習する位置分岐:** `absolute_fourier_v1`（`f120bd0b8`）。新方式では使わない（設計書 3.4）。読み込み互換は維持する。UI 送信漏れは `ea516e2f7` で修正済み。

## 2. オーナー決定事項

| 項目 | 決定 |
|---|---|
| 絶対条件 | 分割学習の更新時間が、分割か全画面かだけを切り替えた同条件の非分割より短いこと |
| VRAM | 同じ切り替え条件で非分割より良いこと。主目的は全画面が載らない4K級を載せること。小さい canvas の1 GiB前後の差は判断材料にしない |
| fine 入口 graph | 方式A（保持）を既定。方式B（再計算）は明示的な選択肢 |
| CFG 全画面 RMS | 方式a（pair 行だけで fine 出口＋head の no-grad survey） |
| halo | fine 段の既定は0 |
| global adapter | 新方式では適用しない。既存 checkpoint の読み書き互換は維持する |
| 固定位置 embedding | 仕組みは残し、既定の `s=0` を維持する。非ゼロ係数の採用はオーナーが判断する |
| 順序 | 実装・勾配・資源・継続状態を検証して本番再開する。長期学習の画質評価はオーナーが行う |

**追記:** オーナーは step 242174 の重み・optimizer・state を選択し、既存 run での継続を指示した。出力直下にも3ファイルを配置済みとの申告である。最新 checkpoint を自動選択せず、この bundle を明示的に指定する。G2 で時間の絶対条件を満たさない場合は、この構成で分割学習を採用しない。

**評価範囲の更新:** オーナーは227更新程度の画質を本番再開のゲートにしないと明示した。エージェントはコードと実装意図の整合性を担保し、長期間の画質評価を代行しない。追加した画質対照は正常停止し、以後の画質生成を取り消す。G3・本番とも、重み・942個のmoment・露出履歴を保持した新データepochは承認済みである。

CPU実装・合成検証の現状と、設計上の境界テンソル見積もりとの差は
[G1監査](../audits/ANIMA_STAGEWISE_G1_20261107.md)を参照する。実重みのGPU検証と227更新の継続確認は [G2監査](../audits/ANIMA_STAGEWISE_G2_20261108.md) に記録している。本番のdispatch確認と再開は未完了である。

## 3. 重み

| step | 場所 | 内容 |
|---|---|---|
| 242174 | `local/anima-resume-20261103/reference/`（読み取り専用）と本番 run の `backup/` | 重み・optimizer・state sidecar。3実験の不変開始基準。新 run の第一候補 |
| 218514 | 本番 run の `backup/` | 重みのみ |
| 289001 | 本番 run の出力ディレクトリ | 最新。見切れの傾向を含む |

本番 run の `backup/` の242174の3ファイルは、2026-11-07 に複製し、SHA256 の一致を確認した。

| ファイル | SHA256 |
|---|---|
| `.safetensors` | `3fd57311ddb750e197983ad8a333768e71422e9ebc7a6713f14ceb984003080f` |
| `_optimizer.pt` | `51f7043f1f1eab43d7cb0c295324c593988f829a46a5e8a923c8677976ba6226` |
| `_state.json` | `d9e885f698581f187b6a1540afda11362dd2db384b3c597dee53885a297384ad` |

**いずれも変更・移動・削除しない。** 本番 run の出力ディレクトリと YAML にも書き込まない。

## 4. 実装の入口

| 対象 | 場所 |
|---|---|
| hybrid の forward | `backend/core/models/anima/residual_unet.py` の `run_rewired_anima` → `backend/core/rewiring/hybrid_modules.py` の `HybridModules.forward_stream` / `HybridExecution` → `backend/core/rewiring/runtime.py` の `run_rewired_stream` |
| 入力埋め込み・adapter・位置分岐の注入 | `backend/core/models/anima/anima_models.py` の `_forward_mini_train_dit_base`（`partition_box` の扱い） |
| 学習プラン・backward | `backend/core/models/anima/partition_training.py` の `training_plan` / `_backward_regions` / `activation_workload` |
| CFG pair | `backend/core/training/anima_experiments.py` の `prepare_pairs` / `paired_forward` / `PartitionPenalty` |
| 入力共有 | `backend/core/training/partition/execution.py` の `group_partition_inputs` / `can_share_partition_inputs` |
| checkpoint 範囲・計時 | `backend/core/models/anima/checkpointing.py` の `partition_scope`、`partition_timing.py` |
| 生成 | `backend/core/models/anima/partition_generation.py` の `AnimaPartitionExecutor` / `generation_model`、`anima_pipeline_ops.py` |
| adapter 宣言・保存 | `backend/core/models/anima/partition_global.py`、`anima_loader.py`、`backend/core/training/adapters/anima_adapter.py` |

`activation_workload` の admission 見積もりは、現行の「tile ごとに全 block」を前提にしている。段別分割の保持構造（設計書 3.2）に合わせて直す必要がある。

## 5. 作業手順

設計書6章の順で進め、各段階を独立にコミットする。

1. 段別の forward 実行器を作る。
2. 勾配受け渡しの backward を作る。共有条件（text・LLM adapter・timestep）の勾配を集約し、clip・optimizer・MLP投影を全段の後に1回だけ行う。
3. CFG RMS の方式a を実装する。
4. checkpoint 宣言 `stagewise_v1` と生成側の実行器を作る。
5. LoRA・ControlNet/LLLite・reference guide・style transfer を段別経路で検証する。ここまでで G1 を判定する。
6. 固定位置 embedding を入れる（パラメータなし、全画面・tile・生成に同一規則）。
7. G0・G2・G3。

G1 は CPU と小さい合成モデルだけで完結させる。新しい学習パラメータは、`param_defaults.py` → `openapi.yaml` → Pydantic → frontend の順で追加する。

## 6. 禁止事項と注意

**禁止事項**
- **バックエンドと学習を勝手に起動しない:** バックエンドサーバー・本番学習の起動・停止・再開は行わない。
- **今回のGPU検証は承認済み:** オーナーは追加RAM 25–35 GiB・allocator上限41 GiBのG0/G2予算を承認し、この一連の実装でGPU使用の再確認は不要と明示した。この予算と外部電力設定を維持する。測定用の成果物は `tools/probe_inventory.py` で台帳へ登録する。本番再開はG0–G3の後とする。
- **他のセッションと作業ツリーを共有している:** `git stash` / `checkout` / `reset` / `add -A` は使わない。コミットは自分の変更ファイルだけを明示パスで行う。
- **公開文書に個人環境の情報を書かない:** 文書には絶対パス・個別画像・prompt・個別 ID を書かない。コミット前に `python tools/doc_publication.py` を実行する。

**注意**
- **Python は venv を使う:** `venv\Scripts\python.exe` を絶対パスで使う。
- **テストの実行方法:** リポジトリのルートから、ファイルを明示し、`PYTHONPATH="backend;backend/tests"` を付けて実行する。
- **既存の失敗と区別する:** 既存の失敗がある。分割関連22ファイルの一括実行では、HEAD でも約100件の失敗と、CUDA 初期化検査の14件のエラーが出る。HEAD を別の worktree に展開した基準と比べ、新規の失敗だけを判断する。
- **frontend の検証:** `frontend/` で `npm run verify -- --build` と `npm run test:contracts` を実行する。
- **backend の確認:** `py_compile` に加え、実際の import でも確認する。

## 7. 完了時の報告

各ゲートの結果を、設計書の該当節か新しい監査文書（`docs/audits/`）に記録し、`docs/guides/DOC_MAP.md` に登録する。報告には、テストの成否、既存失敗との差、未実施の項目を明記する。実測していない数値を改善として書かない。
