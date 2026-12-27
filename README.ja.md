[English](README.md) | [日本語](README.ja.md) | [简体中文](README.zh-CN.md)

# symplect3d (v0.1.0)

> **Mathematics as Truth. Motion as Art.**
> **symplect3d** は、プロシージャル 3D シーンの構築、Beauty と Clay の同時レンダリング、自然環境音の合成を行う CUDA 非依存の Rust ライブラリと CLI です。

## 1. 概要と設計思想

**NVIDIA Warp** の設計に着想を得て、物理フィールド、符号付き距離関数（SDF）、粒子カーネルを Rust で組み合わせます。CPU 実装は Rayon と成分別配列（`Vec3SoA`）を使用します。GPU や CUDA、外部メッシュ、写真テクスチャ、実写映像、音声素材は不要です。

各サンプルで一次レイの交差判定を 1 回だけ行い、交差の有無と結果を両パスで共有します。形状のズレは **0 px** です。Clay は単一の輝度値から **R == G == B** の画素を生成します。CLI と JSON により人の目による確認と AI エージェントの自動検証を併用できます。

## 2. 前提環境と動作検証済み環境

ライブラリと CLI のビルドには Rust と Cargo **1.85 以上**（Edition 2021）が必要です。診断には Python **3.10 以上**、OpenCV、NumPy を、動画化には libx265 対応の FFmpeg と FFprobe を任意で使用します。

### 動作検証済み環境 · 2026-12-27 JST

| 項目 | この環境での実測値 |
| --- | --- |
| OS / Kernel | Debian GNU/Linux 13 (trixie) · `Linux 6.12.115+ x86_64` |
| CPU / RAM | Intel(R) Xeon(R) Processor · 8 vCPUs · 15 GiB RAM · 0 B swap |
| Rust / Cargo | `rustc 1.85.1` / `cargo 1.85.1` |
| FFmpeg / FFprobe | `ffmpeg 7.1.6` / `ffprobe 7.1.6` |
| Python / OpenCV / NumPy | `Python 3.13.5` / `OpenCV 5.1.0` (`opencv-python-headless 5.1.0.95`) / `NumPy 2.5.5` |
| `CARGO_BUILD_JOBS=2 cargo test` | **51 passed, 0 failed** · ライブラリテスト 35 件 + 統合テスト 12 件 + ドキュメントテスト 4 件 · コンパイル警告 0 件 |
| `cargo fmt` / `cargo clippy` / `cargo doc` | **PASS** · `-D warnings` (Clippy, rustdoc) |
| `python3 -m unittest scripts/test_qa_diagnostics.py` | **7 passed, 0 failed** |
| 風の環境音 · `sunset_pole_clouds` · 3.00 s | `15.8 ms` · 48 kHz / 24-bit / stereo PCM WAV · RMS `-17.00 dBFS` · Peak `-4.02 dBFS` |

今回の実測環境は Linux x86_64 です。Linux ARM64、macOS、Windows は未検証です。

### スモークレンダリング · 640×360 · Rayon 2 スレッド

リリースビルドで `--pass both --frame 0 --frames 1 --fps 30 --samples 1`、`RAYON_NUM_THREADS=2` を指定し、各シーンを 1 回実測しました。CLI の計測範囲はレンダリングから形状ハッシュ算出までです。QA と PNG 出力は計測後に行います。所要時間は CPU の負荷で変動します。

| 指標 | `sunset_pole_clouds` | `snow_shore_macro` |
| --- | --- | --- |
| レンダリング時間 | `725.3 ms` | `1803.9 ms` |
| `total_pixels` | `230,400` | `230,400` |
| `geometry_parity_mismatch_px` | `0 px` | `0 px` |
| `clay_max_chroma_diff` | `0` | `0` |
| `clay_non_neutral_px` | `0` | `0` |
| `clay_pct_neutral` | `100.0%` | `100.0%` |
| `clay_edge_overlap_ratio` | `0.9608` | `0.7868` |
| `sobel_gradient_correlation` | `0.905393` | `0.490933` |
| `beauty_mean_luma` | `202.609` | `172.217` |
| `clay_mean_luma` | `124.997` | `137.001` |
| `beauty_clipped_white_pct` | `0.0000%` | `0.0000%` |
| `geometry_hash` | `d3ae9c45d33a497d` | `a1bea83164558379` |
| `engine_matches_images` | `true` | `true` |
| Rust + OpenCV | **PASS** | **PASS** |

## 3. 導入手順と使い方（クイックスタート）

### ビルドと組み込みシーンの確認

```bash
git clone https://github.com/tuzuminami/symplect3d.git
cd symplect3d
export RAYON_NUM_THREADS=2
CARGO_BUILD_JOBS=2 cargo test
CARGO_BUILD_JOBS=2 cargo build --release
./target/release/symplect3d info
./target/release/symplect3d list-scenes
```

### 両シーンのレンダリングと QA JSON の出力

```bash
RAYON_NUM_THREADS=2 ./target/release/symplect3d render \
  --scene sunset_pole_clouds --pass both \
  --width 640 --height 360 --frame 0 --frames 1 --fps 30 --samples 1 \
  --out ./out/pole --qa-json ./out/pole/qa.json

RAYON_NUM_THREADS=2 ./target/release/symplect3d render \
  --scene snow_shore_macro --pass both \
  --width 640 --height 360 --frame 0 --frames 1 --fps 30 --samples 1 \
  --out ./out/shore --qa-json ./out/shore/qa.json
```

### OpenCV で 2 組の画像を検証

Python 仮想環境で実行します。導入済みの場合は先頭のインストール行を省略できます。

```bash
python3 -m pip install opencv-python-headless numpy
python3 -m unittest scripts/test_qa_diagnostics.py

python3 scripts/qa_diagnostics.py \
  --beauty ./out/pole/beauty_0000.png \
  --clay ./out/pole/clay_0000.png \
  --qa-json ./out/pole/qa.json \
  --diag-out ./out/pole/diag &&
python3 scripts/qa_diagnostics.py \
  --beauty ./out/shore/beauty_0000.png \
  --clay ./out/shore/clay_0000.png \
  --qa-json ./out/shore/qa.json \
  --diag-out ./out/shore/diag
```

同じ解像度の RGB8 画像を 2 枚指定します。`--qa-json` を指定すると、解像度とデコード後の各 RGB バッファの CRC32 を Rust レポートと照合し、別の画像との取り違えを検出します。省略時は Clay の無彩色だけで `pass` を判定し、形状関連の値は `null` になります。終了コードは合格が `0`、QA 不合格が `1`、引数や入出力のエラーが `2` です。2 つの CRC32 項目がない旧形式のレポートは再生成してください。

Canny の重なり率は Beauty のエッジから 1 px 以内にある Clay エッジの割合です。Sobel 値は勾配強度のピアソン相関係数です。どちらも陰影で変動し、定義できない場合は `null` になります。平均輝度は出力画素に Rec.709 の重みを適用し、白飛び率は全チャンネルが 255 の画素から求めます。

| `--diag-out` | 診断マップの見方 |
| --- | --- |
| `diag_edge_overlay.png` | 緑は Clay、赤は Beauty、黄はエッジの完全一致 |
| `diag_clay_chroma_heatmap.png` | チャンネル差を 32 倍に増幅、無彩色は黒 |
| `diag_split_beauty_clay.png` | 左が Beauty、右が Clay の等倍比較 |

### 1 フレームのハードカットを確認

```bash
RAYON_NUM_THREADS=2 ./target/release/symplect3d render \
  --scene pole --pass timeline --width 160 --height 90 \
  --frame 239 --frames 2 --fps 30 --samples 7 \
  --out ./out/cut --qa-json ./out/cut/qa.json
```

`--pass timeline` は各フレームに PNG を 1 枚出力します。30 fps では `timeline_0239.png` が Beauty、`timeline_0240.png` が Clay です。30 秒のプリセットは `--fps` に合わせて `[8, 13)` 秒と `[21, 25)` 秒を Clay にします。30 fps では 240～389 と 630～749 が Clay、0～899 の残りが Beauty です。範囲外のフレームは指定できません。

複数フレームを指定すると、レポート名にフレーム番号が付きます。この例の `--qa-json ./out/cut/qa.json` は `qa_0239.json` と `qa_0240.json` を生成します。各レポートは内部で計算した両パスを対象とします。OpenCV 用に両方の PNG を保存する場合は `--pass both` を使います。

### 自然環境音の合成とプレビュー動画の作成

音声コマンドは上記の風音を再現します。任意の動画作成例では 90 フレームをレンダリングし、3 秒の HEVC プレビューを作ります。4K の場合はレンダリング時に `--width 3840 --height 2160` を指定します。`-vf` の行は BT.709 に変換してタグを付けます。省略すると HD や 4K のプレーヤーで色がずれます。

```bash
./target/release/symplect3d audio --scene sunset_pole_clouds \
  --duration 3.0 --out ./out/pole_wind.wav
```

```bash
RAYON_NUM_THREADS=2 ./target/release/symplect3d render \
  --scene pole --pass beauty --width 320 --height 180 \
  --frame 0 --frames 90 --fps 30 --samples 1 --out ./out/clip

ffmpeg -n -threads 2 -filter_threads 2 -framerate 30 -i ./out/clip/beauty_%04d.png -i ./out/pole_wind.wav \
  -vf "scale=out_color_matrix=bt709:out_range=tv,setparams=colorspace=bt709:color_primaries=bt709:color_trc=bt709" \
  -c:v libx265 -x265-params pools=2:frame-threads=1 \
  -crf 18 -pix_fmt yuv420p10le -tag:v hvc1 \
  -c:a aac -b:a 192k -movflags +faststart ./out/preview.mp4
```

### CLI リファレンス

| コマンド | オプション | 出力 |
| --- | --- | --- |
| `info` | — | バージョン、バックエンド、スレッド数、CUDA の要否 |
| `list-scenes` | — | シーン名と説明 |
| `render` | `--scene`, `--pass`, `--width`, `--height`, `--frame`, `--frames`, `--fps`, `--samples`, `--out`, `--qa-json` | PNG 連番と任意の QA レポート |
| `audio` | `--scene`, `--duration`, `--out` | 48 kHz / 24-bit / stereo WAV |

- `--scene` は `sunset_pole_clouds`（`pole`、既定）と `snow_shore_macro`（`shore`）に対応します。`--pass` は `beauty`、`clay`、`both`（既定）、`split`、`timeline` から選びます。
- 幅、高さ、フレーム数、fps、サンプル数には正の整数を指定します。上限は各辺 32,768 px、1 フレーム 67,108,864 画素、1 画素 16,777,216 サンプルです。フレーム番号は 0 始まりで、`u32` の範囲内に収めます。
- `--duration` は正の有限値で、丸めた結果がステレオ 1 サンプルフレーム以上かつ 32 ビット RIFF の容量内である必要があります。既定値は `--help`、バージョンは `--version` で確認できます。
- 終了コードは成功が `0`、レンダリング・QA・入出力の失敗が `1`、引数の誤りが `2` です。`| head` などで標準出力が先に閉じても、レンダリングは最後まで続きます。

### Rust ライブラリとしての利用例

```bash
cargo add --git https://github.com/tuzuminami/symplect3d
```

```rust,no_run
use symplect3d::backend::CpuRayonBackend;
use symplect3d::qa::QaReport;
use symplect3d::render::{try_render_dual, RenderConfig};
use symplect3d::scenes::SunsetPoleCloudsScene;

fn main() -> std::io::Result<()> {
    let scene = SunsetPoleCloudsScene::new();
    let cfg = RenderConfig { width: 640, height: 360, frame: 0, fps: 30, samples: 1 };
    let pair = try_render_dual(&scene, &CpuRayonBackend::new(), cfg)?;
    let qa = QaReport::evaluate("sunset_pole_clouds", cfg.frame, &pair);
    assert!(qa.pass && qa.geometry_parity_mismatch_px == 0 && qa.clay_max_chroma_diff == 0);

    std::fs::create_dir_all("out/example")?;
    pair.beauty.save_png("out/example/beauty.png")?;
    pair.clay.save_png("out/example/clay.png")?;
    qa.save_json("out/example/qa.json")
}
```

独自の形状を描くには `render::Scene` を実装します。独自の力を加えるには `ParticleField::step_with` にクロージャを渡します。ベクトル型の `glam` はこのクレートから再エクスポートしています。

## 4. アーキテクチャと中核不変条件（AI エージェント契約）

`ComputeBackend::try_for_each_mut` は互いに重ならない画像の行や粒子データのブロック単位で CPU カーネルを実行します。`ParticleField::step_with` は任意の加速度関数を受け取り、速度を更新してから位置を計算します。更新値に非有限値があれば元の状態を保持します。GPU 化にはデバイス用バッファと WGSL カーネルが必要です。

### モジュール構成

| モジュール | 責務 |
|---|---|
| `src/main.rs` | CLI コマンド、入力検証、出力ファイル名の決定 |
| `src/backend.rs` | `ComputeBackend` トレイト＆`CpuRayonBackend`（CPU） |
| `src/math.rs` | `Ray`、`Aabb`、決定論的 PCG ハッシュ、2D/3D ノイズ＆fBM、`Vec3SoA` |
| `src/camera.rs` | 物理ベース `Camera` と滑らかな `OrbitTrajectory` |
| `src/sdf.rs` | 構成可能な SDF プリミティブ、スムーズブーリアン、スフィアトレーシング、四面体法線、ソフトシャドウ |
| `src/field.rs` | Warp に着想を得た物理フィールド `WindField`、`WaveField`、`CloudField`、SoA `ParticleField` |
| `src/material.rs` | PBR シェーディング、プロシージャル経年劣化（コンクリート・錆・雪・濡れ砂）、`LightingRig`、空気遠近法 |
| `src/color.rs` | リニア Rec.709 → sRGB パイプライン、AgX 着想フィルムトーンマップ、無彩色 Clay 量子化、三角ディザ |
| `src/render.rs` | ロックステップ `try_render_dual` / `render_dual`、`TimelineSchedule`（1 フレーム Beauty⇔Clay ハードカット）、PNG＆分割出力 |
| `src/audio.rs` | 48 kHz 24-bit ステレオ自然環境音（ASMR）シンセサイザー＆WAV ライター |
| `src/qa.rs` | Rust ネイティブの整合性／色ズレ／輝度検証と JSON レポート出力 |
| `src/scenes/` | すぐ動かせる組み込みシーン（`sunset_pole_clouds`、`snow_shore_macro`） |
| `scripts/qa_diagnostics.py` | OpenCV（`cv2`）定量 QA ＆診断マップ生成スクリプト |
| `tests/`, `scripts/test_qa_diagnostics.py` | Rust 統合テストと OpenCV 回帰テスト |

### 中核となる不変条件

1. **C1 · 形状**　各サンプルで `Scene::trace_primary` を 1 回だけ呼び、`Scene::shade_pair` が交差結果を共有します。1 サンプルでは画素中心、4 サンプルでは 2×2 格子、それ以外では基数 2 と 3 の決定論的な Halton 列を使います。
2. **C2 · Clay**　`clay_to_u8` はディザと量子化の後で `[v, v, v]` を書き込み、全画素で `R == G == B` を保証します。
3. **C3 · タイムライン**　`TimelineSchedule::is_clay_frame` はフレームごとに片方のパスだけを選び、混ぜずに切り替えます。
4. **C4 · ハイライト**　`tonemap_agx` は sRGB 変換前に高輝度域を滑らかに圧縮し、`triangular_dither` はグラデーションの縞を抑えます。
5. **C5 · 音声**　決定論的な 2 回の処理により、一定のメモリ量で 48 kHz 24-bit ステレオ PCM を正規化します。RMS 目標は `-17.0 dBFS`、ピーク上限は `-3.0 dBFS` です。上限を優先するため、組み込みの 30 秒音声の RMS は約 `-20 dBFS` になります。

## 5. AI ワークフロー＆オーケストレーションのコツ

### 5.1 階層型マルチエージェント・オーケストレーション

上位のオーケストレーター（Grok Bot、Muse、Dot、Antigravity、MuseWonder など）が演出方針、出力先、CPU の使用上限、合格条件を管理します。Codex や Claude Code には範囲を絞った実装と相互レビューを割り当てます。別の担当者が結果を再現できるよう、コマンド、フレーム番号、レポート、画像を返してもらいます。

### 5.2 OpenCV を使う視覚レビュー

Claude Opus 5.6 などのマルチモーダルモデルに、元の 2 枚、診断マップ 3 枚、電線の取り付け部と波打ち際の等倍画像を渡します。両パスが同じ交差を見逃すと、形状のズレが 0 px でも空が隙間から見えます。共通の欠陥があれば交差バッファを調べます。動画のちらつきは別途作成した深度マップやオプティカルフローでも追跡できます。

### 5.3 段階的な QA と反復

- 4K で 900 フレームを描画する前に、640×360 または 960×540 で 0、270、450、780 フレームと各カットの前後を確認します。
- 共有環境では `CARGO_BUILD_JOBS=2` と `RAYON_NUM_THREADS=2` を設定します。ジョブごとに出力先を分け、Linux では `flock` で重いレンダリングを直列化します。
- 同一条件で `geometry_hash` を比較します。対象は各画素の最初のサンプルのサーフェス ID と、この 2 シーンでは 0.1 mm 単位に丸めた深度です。一致しても、それ以外の変化は検出できません。
- `NEEDS_FIX` の場合は該当フレームを特定し、回帰テストを追加して再描画します。レポートと等倍画像を確認してから `PASS` にします。

## 6. ロードマップ

- **v0.1.0** では CPU レンダラー、物理フィールド、2 シーン、音声、タイムライン CLI、OpenCV 診断、3 言語のドキュメントを提供します。
- **v0.2.0** では Metal、Vulkan、DirectX 12 に対応するベンダー中立の `wgpu`/WGSL 実装を予定しています。
- **v0.3.0 以降** では流体格子、布とケーブルの動力学、剛体の接触ソルバー、シーングラフのシリアライズを予定しています。

## コントリビューション

Issue とプルリクエストはどなたでも歓迎します。AI を使って作成したものも歓迎します。事前に実行する検査は [CONTRIBUTING.md](CONTRIBUTING.md) を参照してください。

## ライセンス

MIT License — 詳細は [LICENSE](LICENSE) を参照してください。
