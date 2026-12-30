# GPU 検証環境ガイド（macOS Metal / Google Colab ヘッドレス Vulkan）

[English](gpu-verification.md) · **日本語** · [简体中文](gpu-verification.zh-CN.md)

このドキュメントでは、CUDA 非依存・ベンダー中立の `symplect3d` GPU 計算機能（`--features wgpu`）について、ローカルの macOS（Metal）開発環境および Google Colab（ヘッドレス Vulkan・NVIDIA GPU）での検証手順と QA の切り分けをまとめます。

## CPU Ground Truth と GPU アクセラレータの QA 分離

`symplect3d` では、ビット厳密な CPU 基準出力（Ground Truth）と任意の GPU 高速化を明確に分離しています。

| 役割 | ビルド / バックエンド | 保証と対象範囲 |
| --- | --- | --- |
| **CPU Ground Truth** | 既定ビルド（`CpuRayonBackend`, `math::portable`） | CUDA 不要・グラフィックスドライバ不要。スレッド数やプラットフォームを問わずビット単位で再現可能。レンダリング（Beauty/Clay 整合性: `pass: true`、`geometry_parity_mismatch_px == 0`、`clay_max_chroma_diff == 0`）、音声、リリースゲートの基準。 |
| **GPU アクセラレータ** | `--features wgpu`（`src/gpu.rs`、Metal / Vulkan / DX12 / GLES の WGSL） | `gpu::NATIVE`（疑わしい演算の検知と厳密再実行付きネイティブ `f32`）または `gpu::EXACT`（整数演算による IEEE 754 再現）により、CPU とビット単位で一致することを検証。 |

### 現在の `main`（v0.4.0）と今後の v0.5.0

- **現在の `main`（v0.4.0）で動作・検証済みの項目**: `symplect3d info`、`symplect3d info --json`、`tests/gpu.rs`（13 件のドライバ実機テスト）、`src/gpu.rs` の単体テスト（`gpu::tests`）、`examples/gpu_particles.rs`。
- **v0.5.0 統合待ちの項目**: 今後の `--gpu` CLI レンダリングオプションは **`main` に未統合**（v0.5.0 の `wgpu` ブランチとの統合待ち）です。現在の `main` では `symplect3d render` は常に CPU で実行されます。

## 1. クロスプラットフォーム環境診断（`scripts/check_gpu_env.py`）

ビルド前に Python 3.10+ 標準ライブラリのみで動作する診断スクリプトで、OS・GPU・グラフィックス API の状態を確認できます。

```bash
python3 scripts/check_gpu_env.py
python3 scripts/check_gpu_env.py --json --require-hardware
```

主な検査内容:

- **macOS**: `system_profiler SPDisplaysDataType`（JSON 優先・テキストフォールバック）で Apple Silicon / Metal 対応状況を確認し、任意で `vulkaninfo` も確認。
- **Linux**: `nvidia-smi`、`vulkaninfo --summary`、および参照可能な Vulkan ICD マニフェスト（`/usr/share/vulkan/icd.d`、`/etc/vulkan/icd.d`、`VK_DRIVER_FILES`、`VK_ICD_FILENAMES`）を確認。
- **Windows**: PowerShell の `Get-CimInstance Win32_VideoController` を確認し、未利用時は `dxdiag` にフォールバック（ツール不在でも異常終了しない設計）。
- **ソフトウェアフォールバック警告**: `llvmpipe` / `lavapipe` / `SwiftShader` / `Microsoft Basic Render Driver`（WARP）のみが検出された場合や、`nvidia-smi` では NVIDIA 実機が見えるのに `vulkaninfo` がソフトウェア実装へ落ちている場合に明示的に警告します（`--require-hardware` 指定時は終了コード 1）。

ビルド済みバイナリの `info --json` も併せて確認できます。

```bash
python3 scripts/check_gpu_env.py --binary target/release/symplect3d
```

## 2. macOS（Apple Silicon / Metal）ローカル開発

Apple Silicon Mac では追加ドライバなしで `wgpu` の Metal バックエンドをそのまま検証できます。

```bash
# 1. ハードウェア Metal GPU の検出を確認
python3 scripts/check_gpu_env.py --require-hardware

# 2. symplect3d がハードウェア Metal アダプタを認識することを確認
cargo run --release --locked --features wgpu -- info

# 3. 13 件の GPU ビット一致結合テストと 3 件の単体テストを実行
SYMPLECT3D_REQUIRE_GPU=1 WGPU_BACKEND=metal cargo test --locked --features wgpu --test gpu
cargo test --locked --features wgpu --lib gpu::tests

# 4. CPU 対 GPU の粒子シミュレーション比較と速度計測
WGPU_BACKEND=metal cargo run --release --locked --features wgpu --example gpu_particles -- 100000 30
```

Apple Silicon の Metal ドライバは通常の WGSL `f32` 演算で積和融合（FMA）や演算順序の並び替えを行いますが、`tests/gpu.rs` と `examples/gpu_particles.rs` により `gpu::NATIVE` と `gpu::EXACT` が CPU と 1 ビットも違わず一致することを確認できます（例: `20000 20` では CPU・ネイティブ `f32`・整数演算のみのいずれも状態ハッシュ `bc81b0a03c94d436`）。

## 3. Google Colab（ヘッドレス Vulkan）での NVIDIA GPU 検証

[`examples/colab/symplect3d_gpu_verify.ipynb`](../examples/colab/symplect3d_gpu_verify.ipynb) を Google Colab で開き、GPU ランタイム（**ランタイム → ランタイムのタイプを変更 → GPU**）を選択して実行します。

**Google AI Pro（200 CU: T4 / L4 / A100 / G4）** と **無料 T4** の両方に対応しています。

1. **Cell 1 — GPU・OS・ドライバ確認**: `nvidia-smi` で GPU モデル・ドライバ・VRAM と OS 情報を取得し、CU 節約の指針（まず T4 / L4 で検証し、必要なときのみ A100 / G4 を使う）を表示します。
2. **Cell 2 — ヘッドレス Vulkan ローダー設定**: `libvulkan1` と `vulkan-tools` を導入し、Ubuntu と NVIDIA 570/580+ ドライバ間で起きやすい Vulkan ローダー / ICD 不一致（`VK_DRIVER_FILES` / `VK_ICD_FILENAMES` による `nvidia_icd.json` 固定、または検出した `libGLX_nvidia.so.0` を指す ICD の生成）を吸収したうえで、`vulkaninfo --summary` が **実機 NVIDIA ハードウェア Vulkan デバイスを返すことを明示的に検証** します（`llvmpipe` / `lavapipe` / `SwiftShader` のみの場合はエラーで停止）。
3. **Cell 3 — Rust 導入・ビルド・検証実行**: Rust `stable` を導入し、選択可能な `GIT_REF`（`main` または今後の v0.5.0 GPU ブランチ）で `tuzuminami/symplect3d` を取得して `--release --locked --features wgpu` をビルドします。`symplect3d info`、`SYMPLECT3D_REQUIRE_GPU=1 WGPU_BACKEND=vulkan cargo test --locked --features wgpu`（既定は `tests/gpu.rs` + `gpu::tests`、設定で全スイート）、`examples/gpu_particles.rs` を実行し、対象リビジョンに v0.5.0 `--gpu` CLI フラグがあるかも自動判定します。
4. **Cell 4 — 構造化レポート生成・Google Drive 保存**: `/content/symplect3d_gpu_report.json` と `/content/symplect3d_gpu_report.md` を出力します。`/content` リセット前に Google Drive へ保存（またはローカルダウンロード）するオプション付きです。
5. **Cell 5 — ランタイム切断リマインダー**: アイドル時の CU 消費を防ぐため、レポート保存後に **ランタイム → ランタイムを接続解除して削除**（または `DISCONNECT_RUNTIME_NOW = True` で切断）する案内を表示します。

### GPU のない Linux 環境でのソフトウェアフォールバック確認

GPU のない Linux 環境でカーネルの動作のみを確認したい場合は、`mesa-vulkan-drivers`（lavapipe）を導入し、`gpu_particles` の第 3 引数に `any` を渡します。

```bash
WGPU_BACKEND=vulkan LP_NUM_THREADS=1 RAYON_NUM_THREADS=1 \
  cargo run --release --locked --features wgpu --example gpu_particles -- 20000 20 any
```

ソフトウェアフォールバックでの結果は、ハードウェア NVIDIA 検証や性能測定の根拠としては扱いません。

## 4. 検証結果の記録

[AGENTS.md](../AGENTS.md) および [CONTRIBUTING.md](../CONTRIBUTING.md) に従います。

- 実測値・推定値・未検証環境を明確に分けて記録してください。
- コミット SHA、Rust バージョン、OS / ドライババージョン、アダプタ名、バックエンド（`metal` / `vulkan` / `dx12`）、実行コマンド、ビット一致ハッシュを記録してください。
- 生成した証拠ファイルは Git 管理外の `out/` に置き、共有前にローカルのホームディレクトリパスが含まれていないことを確認してください。
