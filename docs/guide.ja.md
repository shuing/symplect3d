[English](guide.md) | 日本語 | [简体中文](guide.zh-CN.md) | [入口へ戻る](../README.ja.md)

# symplect3d 詳しいガイド (v0.1.3)

> **symplect3d** は、プロシージャル 3D シーンの構築、Beauty と Clay の同時レンダリング、自然環境音の合成を行う CUDA 非依存の Rust ライブラリと CLI です。

[入口の README](../README.ja.md) の続きです。実測した環境、全コマンド、数式とそれを計算しているコード、構成と不変条件、AI エージェントとの進め方をまとめています。

## 目次

- [1. 概要と設計思想](#1-概要と設計思想)
- [2. 前提環境と動作検証済み環境](#2-前提環境と動作検証済み環境)
  <br>[動作検証済み環境 · 2026-12-28 JST](#動作検証済み環境--2026-12-28-jst) · [macOS · Apple Silicon での検証 · 2026-12-28 JST](#macos--apple-silicon-での検証--2026-12-28-jst) · [スモークレンダリング · 640×360 · Rayon 2 スレッド](#スモークレンダリング--640360--rayon-2-スレッド)
- [3. 導入手順と使い方（クイックスタート）](#3-導入手順と使い方クイックスタート)
  <br>[ビルドと組み込みシーンの確認](#ビルドと組み込みシーンの確認) · [1 枚の絵を 7 段階で描く](#1-枚の絵を-7-段階で描く) · [両シーンのレンダリングと QA JSON の出力](#両シーンのレンダリングと-qa-json-の出力) · [OpenCV で 2 組の画像を検証](#opencv-で-2-組の画像を検証) · [ベンチマークと再現性の確認](#ベンチマークと再現性の確認) · [1 フレームのハードカットを確認](#1-フレームのハードカットを確認) · [布のシミュレーション](#布のシミュレーション) · [糸のシミュレーション](#糸のシミュレーション) · [皮膚のシェーディング](#皮膚のシェーディング) · [肌を流れる液体](#肌を流れる液体) · [台風に舞う葉](#台風に舞う葉) · [ししおどしの動きと打音](#ししおどしの動きと打音) · [GPU でのカーネル実行](#gpu-でのカーネル実行) · [自然環境音の合成とプレビュー動画の作成](#自然環境音の合成とプレビュー動画の作成) · [CLI リファレンス](#cli-リファレンス) · [Rust ライブラリとしての利用例](#rust-ライブラリとしての利用例)
- [4. 数式と実装の対応](#4-数式と実装の対応)
  <br>[4.1 1 枚の絵の 7 段階](#41-1-枚の絵の-7-段階) · [4.2 距離場とスフィアトレーシング](#42-距離場とスフィアトレーシング) · [4.3 滑らかな和](#43-滑らかな和) · [4.4 柔らかい影](#44-柔らかい影) · [4.5 ノイズと雲](#45-ノイズと雲) · [4.6 波の重ね合わせ](#46-波の重ね合わせ) · [4.7 積分法と名前](#47-積分法と名前) · [4.8 布と糸](#48-布と糸) · [4.9 表面下散乱](#49-表面下散乱) · [4.10 ししおどし](#410-ししおどし) · [4.11 トーンカーブ](#411-トーンカーブ) · [4.12 ディザ](#412-ディザ)
- [5. アーキテクチャと中核不変条件（AI エージェント契約）](#5-アーキテクチャと中核不変条件ai-エージェント契約)
  <br>[水・運動・音の連動](#水運動音の連動) · [モジュール構成](#モジュール構成) · [中核となる不変条件](#中核となる不変条件)
- [6. AI ワークフロー＆オーケストレーションのコツ](#6-ai-ワークフローオーケストレーションのコツ)
  <br>[6.1 階層型マルチエージェント・オーケストレーション](#61-階層型マルチエージェントオーケストレーション) · [6.2 OpenCV を使う視覚レビュー](#62-opencv-を使う視覚レビュー) · [6.3 段階的な QA と反復](#63-段階的な-qa-と反復)
- [7. ロードマップ](#7-ロードマップ)
- [コントリビューション](#コントリビューション)
- [ライセンス](#ライセンス)

## 1. 概要と設計思想

**NVIDIA Warp** の設計に着想を得て、物理フィールド、符号付き距離関数（SDF）、粒子カーネルを Rust で組み合わせます。CPU 実装は Rayon と成分別配列（`Vec3SoA`）を使用します。GPU や CUDA、外部メッシュ、写真テクスチャ、実写映像、音声素材は不要です。

各サンプルで一次レイの交差判定を 1 回だけ行い、交差の有無と結果を両パスで共有します。形状のズレは **0 px** です。Clay は単一の輝度値から **R == G == B** の画素を生成します。CLI と JSON により人の目による確認と AI エージェントの自動検証を併用できます。

1 フレームができるまでの全体の流れです。

<p><picture>
  <source media="(max-width: 600px) and (prefers-color-scheme: dark)" srcset="images/plates/pipeline-narrow-dark.svg">
  <source media="(max-width: 600px)" srcset="images/plates/pipeline-narrow-light.svg">
  <source media="(prefers-color-scheme: dark)" srcset="images/plates/pipeline-dark.svg">
  <img src="images/plates/pipeline-light.svg" width="100%" alt="場面（Scene）→ 場（Fields）→ 1回の交差（One hit）と進み、Beauty と Clay に分かれ、検査（QA）で合流して映像（Film）になる流れ。各駅にソースファイル名がある。">
</picture></p>

## 2. 前提環境と動作検証済み環境

ライブラリと CLI のビルドには Rust と Cargo **1.85 以上**（Edition 2021）が必要です。診断には Python **3.10 以上**、OpenCV、NumPy を、動画化には libx265 対応の FFmpeg と FFprobe を任意で使用します。

### 動作検証済み環境 · 2026-12-28 JST

| 項目 | この環境での実測値 |
| --- | --- |
| OS / Kernel | Debian GNU/Linux 13 (trixie) · `Linux 6.12.115+ x86_64` |
| CPU / RAM | Intel(R) Xeon(R) Processor · 8 vCPUs · 15 GiB RAM · 0 B swap |
| Rust / Cargo | `rustc 1.85.1` / `cargo 1.85.1` |
| FFmpeg / FFprobe | `ffmpeg 7.1.6` / `ffprobe 7.1.6` |
| Python / OpenCV / NumPy | `Python 3.13.5` / `OpenCV 5.1.0` (`opencv-python-headless 5.1.0.95`) / `NumPy 2.5.5` |
| `CARGO_BUILD_JOBS=2 cargo test` | **189 passed, 0 failed** · ライブラリテスト 137 件 + 統合テスト 31 件 + サンプルのテスト 1 件 + ドキュメントテスト 20 件 · コンパイル警告 0 件 |
| `cargo fmt` / `cargo clippy` / `cargo doc` | **PASS** · `-D warnings` (Clippy, rustdoc) |
| `python3 -m unittest scripts/test_qa_diagnostics.py scripts/test_bench.py` | **11 passed, 0 failed** |
| `cargo test --features wgpu --test gpu` | **11 passed, 0 failed** · lavapipe と llvmpipe で実行、実機の GPU は未検証 |
| 風の環境音 · `sunset_pole_clouds` · 3.00 s | `16.0 ms` · 48 kHz / 24-bit / stereo PCM WAV · RMS `-17.00 dBFS` · Peak `-4.02 dBFS` |

### macOS · Apple Silicon での検証 · 2026-12-28 JST

検査は `508a33c` で、時間の計測は1つ前の `b95e091` で実行しました。両者の描画結果はバイト単位で同じです。スレッド数と解像度ごとの所要時間、照合用のチェックサムを含む全体の記録は [issue #8](https://github.com/tuzuminami/symplect3d/issues/8) にあります。

| 項目 | この Mac での実測値 |
| --- | --- |
| OS / Kernel | macOS 27.2.1 · `Darwin 27.2.0 arm64` |
| CPU / GPU / RAM | Apple M3 Pro · 高性能 5 コア + 高効率 6 コア · 14 コア GPU · 18 GB RAM |
| Rust / Cargo | `1.99.1`。検査は `1.85.1` でも実行 |
| Python / OpenCV / NumPy | `Python 3.10.11` / `OpenCV 5.1.0` / `NumPy 2.2.6` |
| `cargo test` | **145 passed, 0 failed** · ライブラリテスト 103 件 + 統合テスト 26 件 + ドキュメントテスト 16 件 |
| `cargo fmt` / `cargo clippy` / `cargo doc` | Rust 1.85.1 で **PASS** · `-D warnings` (Clippy, rustdoc) |
| `python3 -m unittest scripts/test_qa_diagnostics.py scripts/test_bench.py` | **11 passed, 0 failed** |
| `cargo test --features wgpu --test gpu` | **8 passed, 0 failed** · Apple M3 Pro の GPU（Metal）で実行 |
| 風の環境音 · `sunset_pole_clouds` · 3.00 s | `11.1 ms` · RMS `-17.00 dBFS` · Peak `-4.02 dBFS` |
| スモークレンダリング · `sunset_pole_clouds` | レンダリング時間 `179.6 ms` · CPU 時間 `360.0 ms` |
| スモークレンダリング · `snow_shore_macro` | レンダリング時間 `431.7 ms` · CPU 時間 `860.0 ms` |

スモークレンダリングの条件は次の節と同じです。次の節の表にある QA の値は、両シーンの `geometry_hash` を含め、この Mac でもすべて同じでした。4 枚の PNG は Linux の出力とバイト単位で一致しました。計測中は、この Mac で他の処理も動いていました。

その後の変更で、両シーンとも速くなりました。v0.1.2 に、海岸のシーンで 4 本ずつレイを追跡する変更と、雲の密度を 4 段ずつまとめて計算する変更を加えた版では、同じスモークレンダリングが `sunset_pole_clouds` でレンダリング時間 `67.0 ms`、CPU 時間 `120.0 ms`、`snow_shore_macro` でレンダリング時間 `153.1 ms`、CPU 時間 `270.0 ms` でした（2 スレッド、10 回の中央値、他の処理も動作中）。

Windows（x86-64）では、GitHub Actions の自動テストだけを実行しています。Linux ARM64 と Intel Mac は未検証です。

どの環境でも `cargo test --lib portable` を実行すると、正弦、指数関数、べき乗がこのホストと同じビットを返すか確認できます。

### スモークレンダリング · 640×360 · Rayon 2 スレッド

リリースビルドで `--pass both --frame 0 --frames 1 --fps 30 --samples 1`、`RAYON_NUM_THREADS=2` を指定し、各シーンを 10 回描画した中央値を示します。`scripts/bench.py` で v0.1.0 と交互に計測しました。レンダリング時間はレイの追跡、シェーディング、形状ハッシュの算出を含みます。CPU 時間は QA と PNG 出力を含むプロセス全体で全スレッドが使った時間の合計です。所要時間は共有環境の負荷で変動します。

同じ環境で Rayon のスレッド数を 1、2、4 に設定して各 5 回描画しました。どちらのシーンも、両パスの PNG と QA JSON が毎回 v0.1.0（`4810ba3`）とバイト単位で一致しました。

| 指標 | `sunset_pole_clouds` | `snow_shore_macro` |
| --- | --- | --- |
| レンダリング時間 | `288.4 ms` | `550.1 ms` |
| 同時に計測した v0.1.0 のレンダリング時間 | `614.9 ms` | `1469.7 ms` |
| CPU 時間 | `580.0 ms` | `1100.0 ms` |
| 同時に計測した v0.1.0 の CPU 時間 | `1230.0 ms` | `2940.0 ms` |
| `total_pixels` | `230,400` | `230,400` |
| `geometry_parity_mismatch_px` | `0 px` | `0 px` |
| `clay_max_chroma_diff` | `0` | `0` |
| `clay_non_neutral_px` | `0` | `0` |
| `clay_pct_neutral` | `100.0%` | `100.0%` |
| `clay_edge_overlap_ratio` | `0.9608` | `0.7868` |
| `sobel_gradient_correlation` | `0.905393` | `0.490933` |
| `beauty_mean_luma` | `202.609` | `172.217` |
| `clay_mean_luma` | `124.997` | `137.001` |
| `beauty_clipped_white_pct` | `0.0000%` | `0.7622%` |
| `geometry_hash` | `d3ae9c45d33a497d` | `a1bea83164558379` |
| `engine_matches_images` | `true` | `true` |
| Rust + OpenCV | **PASS** | **PASS** |

#10 と #11 の反映後、同じ Linux x86_64 環境で `scripts/bench.py` により `b4250b9` の `main` と比較しました（交互に 10 回ずつ描画した中央値、他の処理も動作中）。`sunset_pole_clouds` のレンダリング時間は、1 スレッドで `749.2 ms` から `252.1 ms`、2 スレッドで `377.8 ms` から `128.1 ms`、4 スレッドで `192.1 ms` から `68.2 ms` に短縮し、CPU 時間は `760.0 ms` から `260.0 ms` に減りました。`snow_shore_macro` は `b4250b9` との差が約 1% 以内でした。両シーンの PNG と QA JSON はすべて `b4250b9` とバイト単位で一致し、160×90 のタイムライン全 900 フレームでも一致しました。3 秒の WAV も一致しました。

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

### 1 枚の絵を 7 段階で描く

水に立つ石の輪を、距離場から完成画まで段階ごとに描き、QA の結果を表示します。Rust 以外は必要ありません。引数は順に、幅、高さ、1 画素あたりのサンプル数、出力先です。

```bash
cargo run --release --example render_stages -- 1280 720 4 out/render_stages
```

上の値は既定値と同じです。出力は `1_distance.png` から `7_beauty.png` までの 7 枚で、それぞれの意味は [4.1 節](#41-1-枚の絵の-7-段階)で説明しています。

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

Canny の重なり率は Beauty のエッジから 1 px 以内にある Clay エッジの割合です。Sobel 値は勾配強度のピアソン相関係数です。どちらも陰影で変動し、定義できない場合は `null` になります。平均輝度は出力画素に Rec.709 の重みを適用し、白飛び率は全チャンネルが 250 以上の画素から求めます。トーンカーブは全チャンネルが 255 になる値を出力せず、250 以上ではハイライトの階調が失われます。

| `--diag-out` | 診断マップの見方 |
| --- | --- |
| `diag_edge_overlay.png` | 緑は Clay、赤は Beauty、黄はエッジの完全一致 |
| `diag_clay_chroma_heatmap.png` | チャンネル差を 32 倍に増幅、無彩色は黒 |
| `diag_split_beauty_clay.png` | 左が Beauty、右が Clay の等倍比較 |

### ベンチマークと再現性の確認

```bash
python3 scripts/bench.py --threads 1 2 4 --runs 5
python3 scripts/bench.py --baseline ../older/target/release/symplect3d --json ./out/bench.json
```

両シーンを描画し、2 枚の PNG と QA JSON の SHA-256 をすべての実行とスレッド数で比較します。`--baseline` を指定すると 2 つのビルドを交互に実行し、ビルド間の一致も確認します。レンダリング時間の中央値と最小値に加え、共有環境でも変動が小さい CPU 時間を表示します。`--json` にはファイル名を指定します。終了コードは出力がすべて一致すれば `0`、不一致や描画・レポート保存の失敗が `1`、引数の誤りが `2` です。

この環境では `RUSTFLAGS="-C target-cpu=native"` を付けても標準ビルドと同じファイルが得られました。640×360、2 スレッドで各ビルドを交互に 5 回ずつ実行したところ、CPU 時間の中央値は海岸で 10.5%、電柱で 8.2% 短縮しました。バイナリの配布には移植性のある標準ビルドを使ってください。

### 1 フレームのハードカットを確認

```bash
RAYON_NUM_THREADS=2 ./target/release/symplect3d render \
  --scene pole --pass timeline --width 160 --height 90 \
  --frame 239 --frames 2 --fps 30 --samples 7 \
  --out ./out/cut --qa-json ./out/cut/qa.json
```

`--pass timeline` は各フレームに PNG を 1 枚出力します。30 fps では `timeline_0239.png` が Beauty、`timeline_0240.png` が Clay です。30 秒のプリセットは `--fps` に合わせて `[8, 13)` 秒と `[21, 25)` 秒を Clay にします。30 fps では 240～389 と 630～749 が Clay、0～899 の残りが Beauty です。範囲外のフレームは指定できません。

複数フレームを指定すると、レポート名にフレーム番号が付きます。この例の `--qa-json ./out/cut/qa.json` は `qa_0239.json` と `qa_0240.json` を生成します。各レポートは内部で計算した両パスを対象とします。OpenCV 用に両方の PNG を保存する場合は `--pass both` を使います。

### 布のシミュレーション

```bash
RAYON_NUM_THREADS=2 cargo run --release --example cloth_drape -- 64 60 ./out/cloth
```

絹、麻、羊毛、濡れた綿の正方形の布を、風の中で球の上に 60 フレームかけて落とします。1 フレームあたりの時間の中央値と最短値、状態のハッシュを表示し、布ごとに OBJ メッシュを書き出します。ハッシュはスレッド数を変えても同じです。引数は 1 辺の頂点数、フレーム数、出力先（省略可）です。組み込みシーンではまだ布を描画しません。

この共有環境では、64×64 頂点の布の計算時間は 1 フレームあたり中央値で 3.3～3.5 ms でした（16 サブステップ、風のノイズ計算を含む）。65,536 頂点以上の布は Rayon のワーカーで計算します。8 vCPU でロードアベレージが 20 前後のとき、256×256 頂点の中央値は 1 スレッドで 54～79 ms、4 スレッドで 33～148 ms でした。最短のフレームはそれぞれ 46 ms と 26 ms です。各サブステップに 3 回ある短い並列処理が最も遅いワーカーを待つため、混雑したマシンでは大きな布も 1 スレッドで実行してください。

### 糸のシミュレーション

```bash
RAYON_NUM_THREADS=2 cargo run --release --example thread_curtain -- 200 45 ./out/threads 960 540 4
```

羊毛、絹、綿、ナイロンの糸と髪の毛を横棒から吊るし、風で球に吹きつけます。同じ風でも、髪の毛は毛糸よりずっと大きくなびきます。繊維ごとに 1 フレームあたりの時間の中央値と最短値、状態のハッシュを表示します。ハッシュはスレッド数を変えても同じです。出力先を指定すると、最後のフレームを Beauty と Clay に描画して QA JSON も書き出し、見えない種類の繊維があれば失敗します。1 画素より細い繊維は 1 画素の太さで描きます。引数は糸の総数、フレーム数、出力先（省略可）、幅、高さ、1 画素あたりのサンプル数です。組み込みシーンではまだ糸を使いません。

この共有環境では、49 頂点の糸 2,000 本を 1 フレーム進める時間の中央値は、1 スレッドで 43～49 ms、2 スレッドで 26～43 ms、4 スレッドで 12～34 ms でした（16 サブステップ、風のノイズ計算を含む。繊維とスレッド数ごとに 3 回計測）。最短のフレームは順に 42 ms、21 ms、11 ms です。状態のハッシュ、PNG、QA JSON は 1、2、4 スレッドで一致しました。

### 皮膚のシェーディング

```bash
RAYON_NUM_THREADS=2 cargo run --release --example skin_fingers -- 960 540 4 ./out/skin
```

4 本の指に横から光を当て、Beauty と Clay を描画します。明るい肌、紅潮した肌、中間の肌、濃い肌の色は、メラニンと血液の量だけから決まります。赤い光は明暗境界を越えてにじみ、指の間の薄い水かきを透過します。引数は幅、高さ、1 画素あたりのサンプル数、出力先（省略可）で、出力先には両方の PNG と QA JSON を保存します。空の画像どうしも 0 px で一致してしまうため、QA レポートを表示したうえで、皮膚が 1 画素も写っていなければ失敗として終了します。組み込みシーンではまだ皮膚を使いません。

この共有環境では、テーブルの計算は皮膚 1 種類あたり約 5 ms でした。640×360、1 サンプルの描画時間は、他の処理で混雑した状態での 5 回の中央値が 1 スレッド 442 ms、2 スレッド 206 ms、4 スレッド 126 ms、最短がそれぞれ 225 ms、114 ms、71 ms です。PNG はバイト単位で一致しました。

### 肌を流れる液体

```bash
RAYON_NUM_THREADS=2 cargo run --release --example shower_film -- 30 960 540 4 ./out/film
```

後ろへ 20 度傾けた凹凸のある肌 3 枚に、水、粘液、シャンプーを同じ量だけ 2 本の筋で注ぎます。1 秒後、水は薄い膜になってほとんど流れ落ち、粘液とシャンプーは厚い塊のままゆっくり下がり続けます。液体ごとに 1 フレームあたりの計算時間の中央値と最短、残った体積、状態のハッシュを表示します。ハッシュはスレッド数によって変わってはなりません。最後のフレームを Beauty と Clay に描画して QA レポートを表示し、3 枚のどれかが写っていなければ失敗として終了します。引数はフレーム数、幅、高さ、1 画素あたりのサンプル数、出力先（省略可）で、出力先には両方の PNG と QA JSON を保存します。組み込みシーンではまだ液膜を使いません。

8 vCPU に対してロードアベレージが 15 前後のこの共有環境では、72×144 セルを 1 フレーム進める時間の中央値は、水が 1 スレッドで 38 ms、2 スレッドで 28 ms、4 スレッドで 24 ms、粘液とシャンプーが同じ順に 159～169 ms、100～116 ms、91～93 ms でした（各 24 フレーム）。最短のフレームは 1 スレッドで水 30 ms、厚い液体 87 ms、4 スレッドで 16 ms と 48 ms です。セルが 0.5 mm の場合、サブステップは 1 フレームあたり水で約 230 回、厚い液体で約 700 回でした。状態のハッシュ、PNG、QA JSON は 1、2、4 スレッドで一致しました。

### 台風に舞う葉

```bash
RAYON_NUM_THREADS=2 cargo run --release --example typhoon_leaves -- 600 30 ./out/leaves 960 540 4
```

突風を伴う風速 18 m/s の風で、カエデ、クスノキ、竹の葉を柱のわきへ吹き飛ばします。種類ごとに 1 フレームあたりの計算時間の中央値と最短、状態のハッシュを表示します。ハッシュはスレッド数によって変わってはなりません。出力先を指定すると、最後のフレームを Beauty と Clay に描画して QA JSON も保存し、葉が 1 画素も写っていなければ失敗として終了します。引数は葉の総数、フレーム数、出力先（省略可）、幅、高さ、1 画素あたりのサンプル数です。組み込みシーンではまだ葉を使いません。

この共有環境では、1 万枚の葉を 1 フレーム進めるのに、スレッド数によらず CPU 時間で約 27 ms かかりました（64 サブステップ、風のノイズ計算を含む）。既定の 16 サブステップでは約 9 ms でした。最短のフレームは 1 スレッドで 12.7 ms、2 スレッドで 12.3 ms、4 スレッドで 3.5 ms です。8 vCPU に対してロードアベレージが 11 前後と混雑していたため、スレッド数ごとに 9 回測った中央値は 1 スレッドで 21～35 ms、2 スレッドで 24～36 ms、4 スレッドで 7～25 ms と大きくばらつきました。状態のハッシュ、PNG、QA JSON はどのスレッド数でも一致しました。

### ししおどしの動きと打音

```bash
RAYON_NUM_THREADS=2 cargo run --release --example shishi_odoshi -- 20 640 360 1 ./out/garden
```

毎秒 0.1 L の水を受けた竹筒が傾き、水鉢に水をこぼしてから、戻る勢いで石を打ちます。引数は順に秒数（整数）、幅、高さ、ピクセルあたりのサンプル数、省略可能な出力先です。最初の衝突まで見るには 7 秒以上、戻って石を打つ音を聞くには 8 秒以上を指定してください。流出量が最大の瞬間を描画し、`beauty.png`、`clay.png`、`qa.json`、`knock.wav` を保存します。衝突が一度もない場合、画面に映らない材質がある場合、または QA に不合格の場合はエラーになります。

このコマンドでの状態のハッシュは `e96d8358d1f493f5`、モノラル音声のハッシュは `b30837ca51bfc773` でした。1、2、4 スレッドで 4 ファイルすべてがバイト単位で一致しました。この環境で各 3 回実行した中央値は、20 秒分の運動の計算に 22.4～22.5 ms、ハッシュ計算を含む音声合成に 14.2～14.6 ms、描画にスレッド数順で 1544.3、791.9、392.1 ms でした。

### GPU でのカーネル実行

```bash
cargo run --release --features wgpu -- info
RAYON_NUM_THREADS=2 cargo run --release --features wgpu --example gpu_particles -- 100000 30
```

cargo の feature `wgpu` を有効にすると、Vulkan、Metal、DirectX 12、OpenGL ES を通じて GPU で計算できます。既定では無効なので、通常のビルドは小さいままで、グラフィックスドライバも不要です。この例は、突風の中の雪を CPU で進めた後、同じ計算を GPU で 2 回行います。1 回目はネイティブの `f32` 演算、2 回目は整数演算だけを使います。それぞれの 1 ステップあたりの所要時間と状態のハッシュを表示し、1 ビットでも違えば失敗します。引数は粒子数とステップ数です。画像の描画は引き続き CPU で行います。

GPU がない環境では、ソフトウェアドライバ（Debian や Ubuntu では `mesa-vulkan-drivers`）を導入し、3 番目の引数に `any` を指定します。Vulkan での 1 スレッドの検証は次のコマンドで再現できます。

```bash
WGPU_BACKEND=vulkan LP_NUM_THREADS=1 RAYON_NUM_THREADS=1 \
  cargo run --release --features wgpu --example gpu_particles -- 20000 20 any
```

20,000 粒子を 20 ステップ進めた結果、CPU と Mesa 25.0.7 のソフトウェアドライバ 2 種で、1、2、4 スレッドのいずれも、またどちらの演算方式でも、状態のハッシュは `bc81b0a03c94d436` でした。この例では、位置と速度の各ビットを 0 の符号まで比較します。1 スレッドでの 1 ステップあたりの経過時間の中央値は、Rust が 3.43 ms（10 回）でした。両ドライバの値は次のとおりです（各 5 回、転送を含む）。

| ドライバ | ネイティブの `f32` | 整数演算のみ |
| --- | --- | --- |
| lavapipe (Vulkan) | 3.79 ms | 13.43 ms |
| llvmpipe (OpenGL) | 3.51 ms | 13.53 ms |

両ドライバとも CPU 上で動作し、自ら演算を融合したり並べ替えたりはしません。Apple M3 Pro の GPU では、Metal でその両方が起こります。WGSL の演算子だけで書いた `a * b + c` は、50,000 組の入力のうち 8,703 組で CPU と異なり、いずれも積和を融合した演算の結果と一致しました。`gpu::NATIVE` の演算では、すべての組が CPU と一致しました。この例の結果も、どちらの演算方式でも CPU とビット単位で一致しました。1 ステップあたりの時間は次のとおりです（転送を含む。10 回の中央値 / 最小値、他の処理も動作中）。

| 粒子数 × ステップ数 | CPU | ネイティブの `f32` | 整数演算のみ |
| --- | --- | --- | --- |
| 20,000 × 20 | 2.37 / 1.41 ms（1 スレッド） | 0.27 / 0.26 ms | 0.42 / 0.41 ms |
| 100,000 × 30 | 4.90 / 3.55 ms（2 スレッド） | 0.47 / 0.45 ms | 1.25 / 1.25 ms |
| 1,000,000 × 30 | 21.42 / 17.07 ms（11 スレッド） | 3.76 / 3.71 ms | 11.40 / 11.37 ms |

他社の GPU は未検証です。

`ParticleField::step` は時刻で決まる突風の成分を 1 ステップに 1 回だけ計算し、全粒子で共有します。20,000 粒子を 40 ステップ進めたとき、粒子ごとに計算する場合と比べて、1、2、4 スレッドで CPU 時間の中央値が 7.5～8.9% 減りました（各スレッド数で両ビルドを交互に 7 回ずつ実行）。経過時間はホストの負荷によってばらつきます。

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
| `info` | — | バージョン、バックエンド、スレッド数、CUDA の要否。feature `wgpu` が有効なら GPU アダプタも表示 |
| `list-scenes` | — | シーン名と説明 |
| `render` | `--scene`, `--pass`, `--width`, `--height`, `--frame`, `--frames`, `--fps`, `--samples`, `--out`, `--qa-json` | PNG 連番と任意の QA レポート |
| `audio` | `--scene`, `--duration`, `--out` | 48 kHz / 24-bit / stereo WAV |

- `--scene` は `sunset_pole_clouds`（`pole`、既定）と `snow_shore_macro`（`shore`）に対応します。`--pass` は `beauty`、`clay`、`both`（既定）、`split`、`timeline` から選びます。
- 幅、高さ、フレーム数、fps、サンプル数には正の整数を指定します。上限は各辺 32,768 px、1 フレーム 67,108,864 画素、1 画素 16,777,216 サンプルです。フレーム番号は 0 始まりで、`u32` の範囲内に収めます。
- `--duration` は正の有限値で、丸めた結果がステレオ 1 サンプルフレーム以上かつ 32 ビット RIFF の容量内である必要があります。既定値は `--help`、バージョンは `--version` で確認できます。
- 終了コードは成功が `0`、レンダリング・QA・入出力の失敗が `1`、引数の誤りが `2` です。`| head` などで標準出力が先に閉じても、レンダリングは最後まで続きます。
- PNG、レポート、WAV は、書き込みが完了した時点で指定の名前になります。失敗や中断があっても不完全なファイルは残らず、以前のファイルがあればそのまま残ります。書き終えたファイルの名前を変更できない場合は失敗となり、新しい内容を持つ隠しファイル `.symplect3d-*.tmp` の名前をエラーに表示します。プロセスを強制終了した場合も、このファイルが残ることがあります。出力先を使う処理がないことを確認してから削除してください。出力名にはこの形式の名前を使わないでください。`render` は、2 つの出力がシンボリックリンク、または Linux と macOS ではハードリンクにより同じファイルになる場合と、出力先を確認できない場合に停止します。
- 既存ファイルを置き換えるとき、権限ビットは引き継がれますが、ACL（アクセス制御リスト）と拡張属性は引き継がれません。Linux では、ACL で特定のユーザーだけに公開していたファイルが、グループ全体から読めるようになります。この制限は、新しいファイルに引き継がれるディレクトリのデフォルト ACL で設定してください。リンク、デバイス、ハードリンクが複数あるファイル、所有者やグループが新規ファイルと異なるファイル、読み取り専用ディレクトリ内など隣に新しいファイルを作れないファイルには直接書き込みます。この場合は、中断すると不完全な内容が残ることがあります。

### Rust ライブラリとしての利用例

```bash
cargo add --git https://github.com/tuzuminami/symplect3d
```

Cargo は依存クレートの release プロファイルを無視します。上記の速度を得るには、利用する側のワークスペースの `[profile.release]` に `codegen-units = 1` と `lto = "fat"` を設定してください。出力はこの設定に左右されません。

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

## 4. 数式と実装の対応

どの項目も「絵 → 一言の説明 → 数式 → 計算しているコード」の順に並べています。数式を飛ばしても話は通じます。関数名のリンクは v0.1.3 の該当行へ、横のファイル名のリンクは現在のファイルへ移動します。

図の曲線、等値線、メッシュは、公開 API の実際の出力から描いたものです。`python3 docs/figures/build.py` が [`examples/figure_data.rs`](../examples/figure_data.rs) を実行して描き直します。図の描き方の決まりは [`docs/figures/STYLE.md`](figures/STYLE.md) にあります（英語）。

### 4.1 1 枚の絵の 7 段階

`cargo run --release --example render_stages` で 7 枚すべてを描けます。場面は水に立つ石の輪で、[`examples/render_stages.rs`](../examples/render_stages.rs) にあります。

| &nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;段&#8288;階&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp; | 見えているもの | 計算する関数 |
|---|---|---|
| <img src="images/stage-distance.jpg" width="260" alt="輪の断面のまわりに広がる、距離の等しい線"> | **1 距離。** 輪を切った断面。どの点も、一番近い表面までの距離を知っています。 | `op_smooth_union`、`fbm3` |
| <img src="images/stage-steps.jpg" width="260" alt="歩数の多い輪郭が明るく浮かぶ輪"> | **2 歩数。** レイが距離を尋ねた回数。縁をかすめるレイほど多くなります。 | `sphere_trace` |
| <img src="images/stage-depth.jpg" width="260" alt="近くが明るく、遠くが暗い深度の絵"> | **3 深度。** 当たるまでに進んだ長さ。 | `Hit::t` |
| <img src="images/stage-normal.jpg" width="260" alt="面の向きを色で表した絵"> | **4 法線。** 面の向きを色に置き換えたもの。 | `estimate_normal` |
| <img src="images/stage-clay.jpg" width="260" alt="灰色の粘土模型のような輪"> | **5 Clay。** 同じ交差に、灰色の光だけを当てたもの。 | `Scene::shade_clay`、`clay_to_u8` |
| <img src="images/stage-light.jpg" width="260" alt="明るい部分が白く飛んだ、色付きの輪"> | **6 光。** 材質、太陽、空、影。明るい部分は白で切れています。 | `Scene::shade_beauty`、`soft_shadow` |
| <img src="images/stage-beauty.jpg" width="260" alt="光がなだらかに収まった完成画"> | **7 Beauty。** 同じ光にトーンカーブとディザをかけた完成画。 | `tonemap_agx`、`triangular_dither` |

5 と 7 は 1 回の呼び出しで同時に得られます。サンプルごとにレイを 1 回だけ追跡し、同じ交差を両方の陰影計算に渡します。

[`try_render_dual`](https://github.com/tuzuminami/symplect3d/blob/v0.1.3/src/render.rs#L291-L393), [`save_png`](https://github.com/tuzuminami/symplect3d/blob/v0.1.3/src/render.rs#L111-L123) · [`src/render.rs`](../src/render.rs)

### 4.2 距離場とスフィアトレーシング

<p><picture>
  <source media="(max-width: 600px) and (prefers-color-scheme: dark)" srcset="images/plates/march-narrow-dark.svg">
  <source media="(max-width: 600px)" srcset="images/plates/march-narrow-light.svg">
  <source media="(prefers-color-scheme: dark)" srcset="images/plates/march-dark.svg">
  <img src="images/plates/march-light.svg" width="100%" alt="1つの目から出る2本のレイを横から見た図。レイに沿って並ぶ円は、安全に進める距離を示す。1本は歩幅を縮めながら岩に当たり、もう1本は棒の下を抜けて何にも当たらない。">
</picture></p>

レイは「一番近い表面まであとどれだけか」を尋ね、その距離だけ安全に進みます。距離がほぼ 0 になるまで、これを繰り返します。

```math
\begin{aligned}
t_{i+1} &= t_i + \max\left(d_i,\ \tfrac{1}{2}\tau_i\right) \\
\tau_i &= \varepsilon\,(1 + 0.015\,t_i) \\
\text{hit when}\quad d_i &\lt \tau_i
\end{aligned}
```

$`d_i`$：$`i`$ 歩目での距離。$`t_i`$：それまでに進んだ長さ。$`\varepsilon`$：許容誤差。遠くの面ほど 1 画素が広い範囲を覆うため、$`t_i`$ とともに大きくします。

法線は、距離が最も速く増える向きです。四面体の頂点にあたる 4 点を調べれば求まります。

```math
\mathbf n = \frac{\mathbf g}{\lVert \mathbf g \rVert}, \qquad \mathbf g = \sum_{j=1}^{4} \mathbf k_j\, d(\mathbf p + \eta\,\mathbf k_j)
```

$`\mathbf k_j`$：4 つの頂点 $`(1,-1,-1)`$、$`(-1,-1,1)`$、$`(-1,1,-1)`$、$`(1,1,1)`$。$`\eta`$：ずらす幅で、許容誤差 $`\tau_i`$ 以上。

[`sphere_trace`](https://github.com/tuzuminami/symplect3d/blob/v0.1.3/src/sdf.rs#L363-L403), [`estimate_normal`](https://github.com/tuzuminami/symplect3d/blob/v0.1.3/src/sdf.rs#L506-L511) · [`src/sdf.rs`](../src/sdf.rs)

### 4.3 滑らかな和

<p><picture>
  <source media="(max-width: 600px) and (prefers-color-scheme: dark)" srcset="images/plates/union-narrow-dark.svg">
  <source media="(max-width: 600px)" srcset="images/plates/union-narrow-light.svg">
  <source media="(prefers-color-scheme: dark)" srcset="images/plates/union-dark.svg">
  <img src="images/plates/union-light.svg" width="100%" alt="2つの円を、3通りの k でつないだ図。0 では離れたまま、0.5 では細い首ができ、1.0 では1つの塊に溶け合う。破線は元の円。">
</picture></p>

2 つの形が、水滴のようにつながります。$`k`$ は、どれだけ離れていても互いに引き合うかを決めます。

```math
\begin{aligned}
h &= \frac{1}{2} + \frac{d_2 - d_1}{2k} \qquad (|d_2 - d_1| \lt k) \\
d &= (1-h)\,d_2 + h\,d_1 - k\,h\,(1-h)
\end{aligned}
```

$`d_1, d_2`$：2 つの形までの距離。$`|d_2-d_1| \lt k`$ の範囲の外では、小さい方をそのまま使います。2 つの距離が等しい所では、表面が $`k/4`$ だけ膨らみます。

[`op_smooth_union`](https://github.com/tuzuminami/symplect3d/blob/v0.1.3/src/sdf.rs#L337-L353) · [`src/sdf.rs`](../src/sdf.rs)

### 4.4 柔らかい影

<p><picture>
  <source media="(max-width: 600px) and (prefers-color-scheme: dark)" srcset="images/plates/shadow-narrow-dark.svg">
  <source media="(max-width: 600px)" srcset="images/plates/shadow-narrow-light.svg">
  <source media="(prefers-color-scheme: dark)" srcset="images/plates/shadow-dark.svg">
  <img src="images/plates/shadow-light.svg" width="100%" alt="斜めの光を受ける球と床の影。k = 4 では縁が広くぼけ、球から遠い側ほど柔らかい。k = 12 で狭まり、k = 64 ではほぼくっきりする。下の曲線は床に届く光の量。">
</picture></p>

太陽へ向かうレイは、途中で物にどれだけ近づいたかを覚えています。ぎりぎりですり抜けた所は半影になります。

```math
\begin{aligned}
s &= \min\left(1,\ \min_i \frac{k\,h_i}{t_i}\right) \\
t_{i+1} &= t_i + \mathrm{clamp}(h_i,\ \Delta_{\min},\ 0.3\,t_{\max})
\end{aligned}
```

$`h_i`$：長さ $`t_i`$ の点から物までの距離。$`k`$：影の鋭さ。$`\Delta_{\min}=\min(t_{\max}/250,\,0.02)`$。物との距離が $`\min(t_{\max}/50000,\,10^{-4})`$ を下回ると、遮られたとみなして 0 を返します。

[`soft_shadow`](https://github.com/tuzuminami/symplect3d/blob/v0.1.3/src/sdf.rs#L615-L651) · [`src/sdf.rs`](../src/sdf.rs)

### 4.5 ノイズと雲

<p><picture>
  <source media="(max-width: 600px) and (prefers-color-scheme: dark)" srcset="images/plates/clouds-narrow-dark.svg">
  <source media="(max-width: 600px)" srcset="images/plates/clouds-narrow-light.svg">
  <source media="(prefers-color-scheme: dark)" srcset="images/plates/clouds-dark.svg">
  <img src="images/plates/clouds-light.svg" width="100%" alt="ノイズが雲になるまでの4段階。元のノイズ、層の上下を薄めたもの、しきい値を超えた部分、細かいノイズで縁を削ったもの。">
</picture></p>

雲は、ノイズから薄い部分を取り除いたものです。粗いノイズが本体を、高さの分布が平らな底と丸い頂を作り、細かいノイズが縁を削ります。

```math
\begin{aligned}
F_n(\mathbf p) &= \frac{\sum_{i=0}^{n-1} 2^{-i}\, N(\mathbf p_i)}{\sum_{i=0}^{n-1} 2^{-i}} \\
\mathbf p_{i+1} &= 2.03\,\mathbf p_i + (13.7,\,-7.3,\,5.1)
\end{aligned}
```

$`N`$：格子点に置いた 0〜1 の乱数を滑らかにつないだ値（`value_noise3`）。1 段進むごとに、約 2 倍細かく、半分の強さになります。

```math
\begin{aligned}
P(h) &= S(0,\,0.18,\,h)\,\bigl(1 - S(0.62,\,1,\,h)\bigr) \\
\mathbf q &= 0.018\,(\mathbf p - 0.65\,t\,\mathbf w) \\
b &= F_4(\mathbf q)\,P(h) - (1 - c) \\
r &= b - 0.18\,\bigl(1 - F_2(2.7\,\mathbf q + (0,\,0.03\,t,\,0))\bigr) \\
\rho &= \mathrm{clamp}(\sigma r,\ 0,\ 1.5)
\end{aligned}
```

$`h`$：層の中での高さ（0〜1）。$`S`$：`smoothstep`。$`c`$：雲の量（`coverage`）。$`\mathbf w`$：風。$`\sigma`$：`density_scale`。$`\rho`$：密度。ノイズで座標をゆがめる処理（ドメインワープ）は行っていません。

[`value_noise3`](https://github.com/tuzuminami/symplect3d/blob/v0.1.3/src/math.rs#L249-L264), [`fbm`](https://github.com/tuzuminami/symplect3d/blob/v0.1.3/src/math.rs#L269-L291), [`shift_octave3`](https://github.com/tuzuminami/symplect3d/blob/v0.1.3/src/math.rs#L314-L319) · [`src/math.rs`](../src/math.rs)<br>[`CloudField::density_from`](https://github.com/tuzuminami/symplect3d/blob/v0.1.3/src/field.rs#L332-L365) · [`src/field.rs`](../src/field.rs)

### 4.6 波の重ね合わせ

<p><picture>
  <source media="(max-width: 600px) and (prefers-color-scheme: dark)" srcset="images/plates/waves-narrow-dark.svg">
  <source media="(max-width: 600px)" srcset="images/plates/waves-narrow-light.svg">
  <source media="(prefers-color-scheme: dark)" srcset="images/plates/waves-dark.svg">
  <img src="images/plates/waves-light.svg" width="100%" alt="大きなうねり、斜めに交わる短いうねり、細かなさざ波を足すと、1つの水面になる。泡は波の頂の近くに現れる。">
</picture></p>

水面は足し算でできています。大きなうねり、それと斜めに交わる短いうねり、さざ波になるノイズの 3 つです。流体の計算ではないため、砕ける波は作れません。

```math
\begin{aligned}
\frac{y}{A} = {} & 0.65 \sin(k\,\mathbf d\cdot\mathbf x + \varphi) \\
& + 0.25 \sin(1.65\,k\,\mathbf d'\cdot\mathbf x + 1.25\,\varphi) \\
& + 0.35\left(F_3(1.4\,\mathbf x - 0.6\,t\,\mathbf d) - \tfrac{1}{2}\right)
\end{aligned}
```

$`A`$：振幅。$`k=2\pi/\lambda`$：波数。$`\varphi = k\,s\,t`$：速さ $`s`$ で進む位相。$`\mathbf d`$：進む向き。$`\mathbf d'`$：それを約 31° 回した向き。$`F_3`$：2D ノイズ `fbm2` の 3 段分。泡は、主なうねりの高い所と、別のノイズの高い所が重なる場所に現れます。

[`WaveField::at_time`](https://github.com/tuzuminami/symplect3d/blob/v0.1.3/src/field.rs#L131-L155), [`WaveFrame::swell`](https://github.com/tuzuminami/symplect3d/blob/v0.1.3/src/field.rs#L195-L197), [`WaveFrame::ripple`](https://github.com/tuzuminami/symplect3d/blob/v0.1.3/src/field.rs#L219-L224), [`WaveFrame::foam`](https://github.com/tuzuminami/symplect3d/blob/v0.1.3/src/field.rs#L228-L232) · [`src/field.rs`](../src/field.rs)

### 4.7 積分法と名前

<p><picture>
  <source media="(max-width: 600px) and (prefers-color-scheme: dark)" srcset="images/plates/phase-narrow-dark.svg">
  <source media="(max-width: 600px)" srcset="images/plates/phase-narrow-light.svg">
  <source media="(prefers-color-scheme: dark)" srcset="images/plates/phase-dark.svg">
  <img src="images/plates/phase-light.svg" width="100%" alt="揺れるおもりを、位置と速度の平面に描いた図。陽的オイラー法は外へ広がる渦になり、エネルギーは60歩で約10倍に増える。このエンジンの半陰的な方法は閉じた輪にとどまり、エネルギーは小さく揺れるだけ。">
</picture></p>

シミュレーションは、時間を細かく刻んで進みます。先に速度を更新し、その新しい速度で動かすと、揺れるおもりは揺れ続けます。古い速度で動かすと、1 歩ごとにエネルギーが増えてしまいます。

```math
\begin{aligned}
\mathbf v_{n+1} &= \mathbf v_n + \mathbf a(\mathbf p_n, \mathbf v_n)\,\Delta t \\
\mathbf p_{n+1} &= \mathbf p_n + \mathbf v_{n+1}\,\Delta t
\end{aligned}
```

$`\mathbf p, \mathbf v`$：位置と速度。$`\mathbf a`$：加速度。$`\Delta t`$：時間の刻み。

力が位置だけで決まるとき、この更新は位置と運動量の平面で面積を保ちます。この性質を「シンプレクティック（symplectic）」と呼び、symplect3d という名前もこの言葉に通じています。図は単位ばねを $`\Delta t = 0.2`$ で計算したものです。$`p^2 + v^2 - \Delta t\,p\,v`$ が一定に保たれ、エネルギーは最初の 0.91〜1.11 倍に収まります。陽的オイラー法は比較のために描いただけで、このクレートでは使っていません。

これが成り立つのは、抵抗のない力を `step_with` に渡した場合です。`ParticleField::step` は速度に依存する風の抗力を含むため、エネルギーは意図どおり減っていきます。布と糸には、次に説明する別の方法を使います。

[`ParticleField::step_with`](https://github.com/tuzuminami/symplect3d/blob/v0.1.3/src/field.rs#L438-L480), [`ParticleField::step`](https://github.com/tuzuminami/symplect3d/blob/v0.1.3/src/field.rs#L415-L421) · [`src/field.rs`](../src/field.rs)

### 4.8 布と糸

<p><picture>
  <source media="(max-width: 600px) and (prefers-color-scheme: dark)" srcset="images/plates/cloth-narrow-dark.svg">
  <source media="(max-width: 600px)" srcset="images/plates/cloth-narrow-light.svg">
  <source media="(prefers-color-scheme: dark)" srcset="images/plates/cloth-dark.svg">
  <img src="images/plates/cloth-light.svg" width="100%" alt="麻の布が球に落ちる3つの瞬間。平らな状態、球に沿って折れる途中、ひだになって垂れた状態。">
</picture></p>

布は、長さを変えまいとする糸の網です。細かい 1 歩ごとに、まず網を落下させ、次に糸を 1 本まるごと元の長さへ引き戻します。

```math
\begin{aligned}
& \bigl((1+\gamma)\,J W J^{\mathsf T} + \tilde\alpha\bigr)\,\lambda \\
& \qquad = -\bigl(C + \gamma\,J\,(\mathbf x - \mathbf x_{\text{old}})\bigr) \\
& \Delta\mathbf x = W J^{\mathsf T} \lambda, \qquad \tilde\alpha = \frac{\alpha}{\Delta t^2}
\end{aligned}
```

$`C`$：各区間がどれだけ長すぎるか。$`J`$：位置による $`C`$ の微分。$`W`$：質量の逆数。$`\alpha`$：柔らかさ（剛性の逆数）。$`\gamma`$：減衰。$`\lambda`$：張力。

この方法は XPBD（拡張された位置ベースの力学）と呼ばれます。糸に沿うと行列は三重対角になるため、往復 1 回の計算で直接解けます。その後、速度を $`(\mathbf x - \mathbf x_{\text{old}})/\Delta t`$ とします。図は `Fabric::LINEN`、41 × 41 頂点の、5、13、45 フレーム目です。

[`newton`](https://github.com/tuzuminami/symplect3d/blob/v0.1.3/src/yarn.rs#L224-L318), [`finish`](https://github.com/tuzuminami/symplect3d/blob/v0.1.3/src/yarn.rs#L393-L449) · [`src/yarn.rs`](../src/yarn.rs)<br>[`Cloth::step_with`](https://github.com/tuzuminami/symplect3d/blob/v0.1.3/src/cloth.rs#L332-L455), [`springs`](https://github.com/tuzuminami/symplect3d/blob/v0.1.3/src/cloth.rs#L571-L605) · [`src/cloth.rs`](../src/cloth.rs)

### 4.9 表面下散乱

<p><picture>
  <source media="(max-width: 600px) and (prefers-color-scheme: dark)" srcset="images/plates/skin-narrow-dark.svg">
  <source media="(max-width: 600px)" srcset="images/plates/skin-narrow-light.svg">
  <source media="(prefers-color-scheme: dark)" srcset="images/plates/skin-dark.svg">
  <img src="images/plates/skin-light.svg" width="100%" alt="3種類の肌に横から光を当て、平らな面と指で比べた図。指では、影との境目を越えて赤みのある光がにじむ。曲線は、赤が最も遠くまで届くことを示す。">
</picture></p>

肌に入った光は、中をさまよって別の場所から出てきます。赤が最も遠くまで届くため、指の影の境目は赤みを帯びます。

```math
\begin{aligned}
E(\cos\theta,\,\kappa) &= \sum_{l} c_l\, R\!\left(\kappa\sqrt{l(l+1)}\right) P_l(\cos\theta) \\
\max(0, x) &= \sum_{l} c_l\, P_l(x)
\end{aligned}
```

$`\theta`$：法線と光の角度。$`\kappa`$：平均曲率。$`P_l`$：ルジャンドル多項式。$`R(k)`$：空間周波数 $`k`$ で明るさが変わる光を平らな多層に当てたとき、戻ってくる割合。和は $`l=128`$ まで計算し、残りの項は同じ減衰として扱います。

各層の中で、光は次の割合で弱まります。

```math
q = \sqrt{3\,\mu_a\,(\mu_a + \mu_s') + k^2}
```

$`\mu_a`$：吸収係数。$`\mu_s'`$：換算散乱係数。図は、プリセット `Skin::LIGHT`、`MEDIUM`、`DARK` について、平らな面と半径 8 mm の指を比べたものです。

[`Subsurface::new`](https://github.com/tuzuminami/symplect3d/blob/v0.1.3/src/subsurface.rs#L178-L262), [`Subsurface::diffuse`](https://github.com/tuzuminami/symplect3d/blob/v0.1.3/src/subsurface.rs#L274-L284), [`exitance`](https://github.com/tuzuminami/symplect3d/blob/v0.1.3/src/subsurface.rs#L57-L90) · [`src/subsurface.rs`](../src/subsurface.rs)

### 4.10 ししおどし

<p><picture>
  <source media="(max-width: 600px) and (prefers-color-scheme: dark)" srcset="images/plates/shishi-narrow-dark.svg">
  <source media="(max-width: 600px)" srcset="images/plates/shishi-narrow-light.svg">
  <source media="(prefers-color-scheme: dark)" srcset="images/plates/shishi-dark.svg">
  <img src="images/plates/shishi-light.svg" width="100%" alt="竹筒に水がたまり、傾き、戻って石を打つ。下は28秒間の傾きと打音で、どちらも同じシミュレーションの結果。">
</picture></p>

口の側に水がたまり、その重さが勝つと筒が傾きます。水をこぼして軽くなると、戻って石を打ちます。戻る速さが、音の大きさと明るさを決めます。

```math
\begin{aligned}
I\,\dot\omega = {} & g\,\bigl(M\cos\theta - \rho\,(X\cos\theta - Y\sin\theta)\bigr) \\
& - \text{losses} \\
\dot V = {} & Q_{\text{in}} - \tfrac{1}{2} A \sqrt{g h}
\end{aligned}
```

$`\theta, \omega`$：傾きと、その速さ。$`I`$：筒と水の慣性モーメント。$`M`$：支点まわりの、筒の質量の一次モーメント。$`X, Y`$：水の体積 $`V`$ の一次モーメント。$`\rho`$：水の密度。$`A`$：縁より上に開いた断面積。$`h`$：縁から水面までの高さ。損失は、水が運び去る運動量と、支点の乾いた摩擦です。時間は中点法で進めます。

```math
\begin{aligned}
\delta &= \left(\frac{5\,m v^2}{4K}\right)^{2/5}, \qquad T = 2.943\,\frac{\delta}{v} \\
s(t) &= m v\,(1+e) \sum_i g_i\, e^{-6.908\,t/T_i} \sin(2\pi f_i t)
\end{aligned}
```

$`m, v`$：打つ点での実効質量と速さ。$`K`$：ヘルツ接触の剛性。$`\delta`$：へこみの深さ。$`T`$：触れている時間。$`e`$：反発係数。$`f_i, T_i, g_i`$：各共鳴の周波数、60 dB 減衰する時間、強さ。$`s`$ の式は、ごく短い打撃の場合です。触れている時間が長いと力が $`T`$ の間に広がり、高い共鳴が弱まります。

図では、`Tube::BAMBOO` の口が上がっている間だけ毎秒 0.1 L を注いでいます。約 0.54 L で傾き、約 7.2 秒ごとに石を打ちます。

[`rates`](https://github.com/tuzuminami/symplect3d/blob/v0.1.3/src/shishi_odoshi.rs#L710-L740), [`midpoint`](https://github.com/tuzuminami/symplect3d/blob/v0.1.3/src/shishi_odoshi.rs#L743-L759), [`spill`](https://github.com/tuzuminami/symplect3d/blob/v0.1.3/src/shishi_odoshi.rs#L696-L705), [`Strike::blow`](https://github.com/tuzuminami/symplect3d/blob/v0.1.3/src/shishi_odoshi.rs#L227-L237), [`Tube::modes`](https://github.com/tuzuminami/symplect3d/blob/v0.1.3/src/shishi_odoshi.rs#L126-L155) · [`src/shishi_odoshi.rs`](../src/shishi_odoshi.rs)<br>[`ring`](https://github.com/tuzuminami/symplect3d/blob/v0.1.3/src/audio.rs#L274-L356) · [`src/audio.rs`](../src/audio.rs)

### 4.11 トーンカーブ

<p><picture>
  <source media="(max-width: 600px) and (prefers-color-scheme: dark)" srcset="images/plates/tone-narrow-dark.svg">
  <source media="(max-width: 600px)" srcset="images/plates/tone-narrow-light.svg">
  <source media="(prefers-color-scheme: dark)" srcset="images/plates/tone-dark.svg">
  <img src="images/plates/tone-light.svg" width="100%" alt="明るさに対する画素値の曲線。単純な切り詰めは急に白に達し、トーンカーブはなだらかに近づく。橙色の光を明るくしていくと、切り詰めでは平板な黄色になり、トーンカーブでは白へ溶けていく。">
</picture></p>

画面の白には上限がありますが、夕日にはありません。明るい光を切り捨てる代わりに、なだらかに白へ近づけます。その途中で色も薄れていきます。

```math
\begin{aligned}
y &= \frac{x\,(2.51\,x + 0.03)}{x\,(2.43\,x + 0.59) + 0.14} \\
e &= \max(u - 0.94,\ 0) \\
z &= \min(u,\,0.94) + \frac{0.06\,e}{e + 0.06}
\end{aligned}
```

$`x`$：3 色をわずかに混ぜる行列をかけた後の線形の色。$`u`$：混ぜた分の大半を戻す行列を $`y`$ にかけた値。$`z`$：sRGB に変換する前の値。この混ぜ合わせがあるため、鮮やかな光も白に近づきます。AgX に着想を得た曲線で、他のソフトウェアの AgX 変換とは異なります。どれほど明るい光でも、ディザの前の画素値は 255 のうち約 252 で止まります。

Clay は、1 つの輝度 $`L`$ に、より単純な曲線を使います。

```math
\text{Clay} = \frac{L}{1 + L}
```

[`tonemap_agx`](https://github.com/tuzuminami/symplect3d/blob/v0.1.3/src/color.rs#L11-L33), [`clay_to_u8`](https://github.com/tuzuminami/symplect3d/blob/v0.1.3/src/color.rs#L79-L86) · [`src/color.rs`](../src/color.rs)

### 4.12 ディザ

<p><picture>
  <source media="(max-width: 600px) and (prefers-color-scheme: dark)" srcset="images/plates/dither-narrow-dark.svg">
  <source media="(max-width: 600px)" srcset="images/plates/dither-narrow-light.svg">
  <source media="(prefers-color-scheme: dark)" srcset="images/plates/dither-dark.svg">
  <img src="images/plates/dither-light.svg" width="100%" alt="なだらかなグラデーションを3段の灰色に丸めると段差が見える。丸める前にノイズを足すと、列ごとの平均は元のグラデーションに沿う。ノイズは −1〜1 階調の三角形の分布。">
</picture></p>

画面の階調は 1 色あたり 256 段です。なだらかな空では、その段差が縞に見えることがあります。丸める前にわずかなノイズを足すと、縞が細かい粒に変わります。

```math
\begin{aligned}
v &= \mathrm{round}\bigl(255\,s + u_1 - u_2\bigr) \\
p(x) &= 1 - |x| \quad (|x| \le 1)
\end{aligned}
```

$`s`$：0〜1 に符号化した値。$`u_1, u_2`$：画素とフレームから作る、0〜1 の独立な 2 つの一様乱数。$`p`$：その差の分布で、三角形になります。3 色に同じノイズを足すため、灰色は灰色のまま変わらず、Clay は `R == G == B` を保ちます。

[`triangular_dither`](https://github.com/tuzuminami/symplect3d/blob/v0.1.3/src/color.rs#L58-L64), [`clay_to_u8`](https://github.com/tuzuminami/symplect3d/blob/v0.1.3/src/color.rs#L79-L86) · [`src/color.rs`](../src/color.rs)

## 5. アーキテクチャと中核不変条件（AI エージェント契約）

`ComputeBackend::try_for_each_mut` は互いに重ならない画像の行や粒子データのブロック単位で CPU カーネルを実行します。複数の要素が失敗した場合は、スレッド数にかかわらず、最も小さいインデックスのエラーを返します。`ParticleField::step_with` は任意の加速度関数を受け取り、速度を更新してから位置を計算します。更新値に非有限値があれば元の状態を保持します。これらのクロージャは CPU でのみ動作します。GPU 用のカーネルは WGSL で書き、`gpu::Gpu` から実行します。

`Scene::prepare_frame` を実装すると、設定の検証後に描画ごとに 1 回だけ `render::SceneFrame` を構築できます。異なる時刻の描画を並行して実行できるよう、`cfg.time_sec()` に対応する状態はフレームに持たせます。既定では従来のシーンのメソッドを呼びます。電柱のシーンは `sdf::CapsuleBatch` で半径の等しい電線の 4 区間をまとめて評価します。海岸のシーンは `WaveField::at_time` で波の向きと位相のずれを求め、波高と泡の計算に使い回します。隣り合うレイをまとめて追跡するには `SceneFrame::trace_batch` を実装します。海岸のシーンはこれを使い、4 本ずつベクトル演算で追跡します。

`sdf::SdfSample::union_bounded` は、距離の下限が現在の距離以上なら、計算コストの高いフィールドの評価を省きます。下限には動きとプロシージャルな変位を含めます。下限が実際の距離を超える可能性があれば `union` を使います。

レイに沿って低周波の 2D ノイズを評価するときは、`trace_primary` の中でレイごとに `math::Fbm2Memo` を 1 つ作ります。結果は `fbm2` とビット単位で一致します。最大 4 オクターブをまとめて計算し、同じ格子セルにいる間は計算済みの隅の値を使い回します。ほとんどのステップでセルが変わる場合は `fbm2` のほうが高速です。

`cloth::Cloth` は `cloth::Fabric` の長方形の布をシミュレーションします。プリセットの `SILK`、`LINEN`、`COTTON`、`WOOL` は格子の細かさに依存しない代表的な SI 単位の値で、`Fabric::wet` はどの生地も濡らせます。`Cloth::step_with` は風速と衝突形状をクロージャで受け取るため、`WindField::sample` やシーンの SDF をそのまま渡せます。各サブステップで、伸びと曲げは糸全体を直接法で解き、せん断はガウス・ザイデル法を 1 回適用します。糸 8 本ごとの固定ブロックと正確に丸められる演算だけを使うため、スレッド数を変えてもビット単位で同じ結果になります。計算に失敗した場合は元の状態を保持します。布どうしの衝突は扱わず、衝突形状は 1 ステップの間は静止しているものとして扱います。強い風の中では糸が伸びすぎるため、`substeps` を増やしてください。平均 5 m/s の突風混じりの風では、41×41 頂点の 1 m 四方の布が、既定の 16 サブステップで最大 32%、64 サブステップで最大 14% 伸びました。

`strand::Strands` は、1 種類の `strand::Fiber` からなる糸、髪の毛、針金をシミュレーションします。プリセットの `HAIR`、`SILK`、`COTTON`、`WOOL`、`NYLON` は代表的な SI 単位の値で、`Fiber::solid` は直径、密度、ヤング率から丸い単繊維の値を求めます。長さは 1 本ごとに変えられますが、頂点数は全部で共通です。`Strands::step_with` は風速と衝突形状をクロージャで受け取り、伸びと曲げを布と同じ直接法で解きます。糸の線分は 1 サブステップの間に大きく回ることがあるため、伸びの計算は、すべての長さか張力の誤差が 1% 以内に収まるまで繰り返します。嵐の中で残った誤差は、最後に幾何学的な補正で抑えます。49 頂点、長さ 0.7 m の糸の伸びは、16 サブステップの場合、平均 5 m/s と 30 m/s の突風混じりの風の中で最大 2.1% でした。5 m/s の風で球に当たると一部の区間が一時的に最大 12% 伸び、64 サブステップでは 3% でした。空気の力は丸い円柱の抗力として扱い、抗力係数はレイノルズ数によって変わります。糸 8 本ごとの固定ブロックと正確に丸められる演算だけを使うため、スレッド数を変えてもビット単位で同じ結果になります。計算に失敗した場合は元の状態を保持します。衝突するのは頂点だけなので、線分は巻きつく曲面より十分短くしてください。糸のねじれ、もともとの巻きぐせ、糸どうしの衝突は扱いません。

糸を描くには、`Strands::segments` を `sdf::CapsuleTree` に渡します。半径が共通の何千本ものカプセルから最も近いものを探し、全部を調べた場合とビット単位で同じ距離を返します。`CapsuleTree::distance_below` は、ほかの面のほうが近ければ木の大部分を省きます。

`subsurface::Subsurface` は、半透明の物体について `LightingRig::shade_beauty` の拡散項を置き換えます。画素ごとではなく、材質ごとに 1 回だけ作成します。`subsurface::Skin` はメラニン、血液、酸素飽和度、表皮の厚さから層を組み立て、プリセットとして `LIGHT`、`MEDIUM`、`DARK` を備えます。`Subsurface::new` には、蝋など任意の `Layer` の積み重ねを SI 単位で渡せます。拡散方程式を空間周波数ごとに解いて 2 つのテーブルに保存するため、`Subsurface::shade` は表引きだけで済みます。シーンの長さはメートル単位にしてください。法線と平均曲率は `sdf::normal_and_curvature` で、厚さは内向き法線に沿った `sdf::path_inside` で求めます。物体自身の影は明暗境界の先に回り込む光を消してしまうため、`shadow` に含めないでください。同じ層を通るランダムウォークと比べると、平らな明るい肌は 4～9% 明るめでした。球の光が当たる側は、半径 10 mm では 5% 以内で一致し、半径 4 mm では赤が 9～22% 暗めでした。

`film::Film` は、正方形の格子で区切った平らな面を、1 種類の `film::Liquid` の薄い層で覆います。プリセットの `WATER`、`SALIVA`、`MUCUS`、`SHAMPOO` は代表的な SI 単位の値で、`Liquid::simple` は粘度がせん断によって変わらない液体を作ります。面は独自の座標系を持ち、X が右、Y が面に沿って上、Z が面から外向きです。そのため、重力の向きを変えるだけで壁にも床にも天井にもなります。`Film::set_relief` は緩やかな凹凸を付け、`Film::pour` は液体を一度に加えます。`Film::step_with` には、1 秒間に降り注ぐ厚さを返すクロージャを渡します。縁は壁として扱われ、`Drains` で指定した辺からだけ流れ出ます。速度は膜の深さ方向に平均し、重力、表面張力、慣性、壁の抵抗を計算します。理論値との差は、Nusselt と Ellis の流下膜で 0.1% 以内、Jeffreys の排液で 1% 以内、乾いた壁を下る液の先端（Huppert）で 3% 以内、さざ波が平らになる速さで 1% 以内であることをテストで確認しています。サブステップ数は自動で決まり、体積は丸め誤差の範囲で保存されます。表面張力があると、サブステップ数は 1 m あたりのセル数の 2 乗と最大の厚さの平方根に比例して増えるため、厚い液体には 1 mm 以上のセルを使ってください。正確に丸められる演算だけを使うため、スレッド数を変えてもビット単位で同じ結果になります。計算に失敗した場合は元の状態を保持します。液体は面全体を濡らすものとして扱うため、玉になる、滴り落ちる、糸を引くといった動きは再現しません。

液膜を描くには、下の面の高さに `Film::sample` の値を足します。面上の任意の位置について、滑らかに補間した厚さと傾きを返します。

`leaf::Leaves` は 1 種類の `leaf::Leaf` からなる葉の群れをシミュレーションします。葉は 1 枚ずつ、6 自由度で動く楕円形の剛体の板として扱います。プリセットの `MAPLE`、`GINKGO`、`CAMPHOR`、`BAMBOO` は代表的な SI 単位の値です。`Leaves::step_with` は布と同じように風速と衝突形状をクロージャで受け取ります。葉は散らばっているため、`at_time` ではなく `WindField::sample` を渡してください。空気の力は Andersen、Pesavento、Wang（2005）の準定常モデルを 3 次元に拡張したもので、楕円板の付加質量を含みます。軽い円板はひらひらと揺れ、重い円板は回転しながら落ちます。水中で測定された 3 種類のアルミニウム板と比べると、横方向の平均の速さは 20% 以内、沈む速さと回転の速さは 2 倍以内の差に収まりました。既定の 1 フレーム 16 サブステップは風速 10 m/s 程度までに向きます。嵐の中では軽い葉の回転が遅くなりすぎるため、64 に増やしてください。葉 8 枚ごとの固定した組と正確に丸められる演算だけを使うため、スレッド数を変えてもビット単位で同じ結果になります。計算に失敗した場合は元の状態を保持します。葉のしなり、渦の放出、葉どうしの衝突は扱いません。`Leaves::to_blade` はワールド座標を葉の座標系に変換するため、そこで `sdf::sd_leaf_y` など任意の SDF を使って葉の形を与えられます。

`gpu::Gpu` は WGSL カーネルを実行します。利用には cargo の feature `wgpu` が必要です。`Gpu::open` はハードウェア GPU を選び、使う前に 1,024 点のノイズを CPU の結果と照合します。該当する GPU がなければエラーを返すので、呼び出し側は CPU に切り替えれば同じビットを得られます。`Gpu::step_particles` の結果は `ParticleField::step` とビット単位で一致します。ステップ間も粒子は GPU 上に残るので、多くの時刻をまとめて渡してください。`Gpu::fbm3` は多数の点のノイズを一括で計算します。

粒子数やステップ数が多い場合は、粒子と時刻の配列を確保する前に `Gpu::check_particle_batch(particles, steps)` でデバイスのサイズ制限を確認してください。ステップが拒否された場合は、再試行の前に入力を確認してください。CPU の `ParticleField::step` は更新値が不正だとパニックになります。

独自の WGSL モジュールは `Gpu::kernel` でコンパイルし、**同じ `Gpu` インスタンス**の `Gpu::launch` で実行します。要素数とパス数がともに正ならデータを 1 ワード以上渡し、配列の範囲内で読み書きします。各要素が書き込めるのは、ほかの要素が読み書きしないワードだけです。カーネルが要素を拒否すると、エラーは最初に失敗したパスの最小の要素番号を示し、入力は変更されません。

ビットの一致が必要なカーネルでは、`f32` の演算を直接書かないでください。WGSL では、非正規化数を 0 にするか、積と和を融合するか、どちらの方向に丸めるかがドライバに任されています。代わりに、次のどちらかのモジュールをカーネルに組み込みます。使える関数は同じで、どちらも CPU と同じビットを返します。

- `gpu::EXACT` は IEEE 754 の加減乗除と平方根を `u32` 演算だけで計算します。`u32` 演算の結果はどの GPU でも一つに決まります。その代わり、`f32` 演算 1 回につき数十回の整数演算が必要です。
- `gpu::NATIVE` は加算、減算、乗算にネイティブの `f32` を使うため、より高速です。演算結果をコンパイラから隠し、ドライバによる融合や並べ替えを防ぎます。非正規化数を 0 にする処理やオーバーフローで結果が変わりうる要素には印を付け、同じパスの中で `gpu::EXACT` を使って計算し直します。

`gpu::NATIVE` を使うカーネルでは、最後の演算より後、最初の書き込みや `fail` の呼び出しより前に `if retry(item) { return; }` を置いてください。この行がないカーネルは、疑わしい結果が出た時点で拒否されます。`Gpu::open` は 12,688 組の値でデバイスの丸めを CPU と照合します。1 組でも違えば `Gpu::native` は false を返し、このモジュールは `gpu::EXACT` に置き換わります。速度を比較するときは、`Gpu::set_native(false)` で同じ状態にできます。

`gpu::NOISE` はどちらのモジュールとも組み合わせられます。`Gpu::fbm3` と `Gpu::step_particles` は `gpu::NATIVE` を使います。WGSL ファイルは `math::fbm3`、`WindField`、`ParticleField::step` と同じ演算を同じ順序で行うため、変更するときは必ず両方をそろえてください。

### 水・運動・音の連動

`shishi_odoshi::ShishiOdoshi::new(Tube::BAMBOO)` で開始します。`step_with` に渡すクロージャはサブステップごとに時刻（秒）と傾き（ラジアン）を受け取ります。筒に入る流量を m³/s で返し、水が口を外れたら 0 を返してください。`TubeStep::default()` は 1/30 秒を 32 サブステップで進めます。水面は水平と仮定し、流入する水の勢いが筒に与える力は無視します。`Tube::tipping_volume` は支点の摩擦がない場合の値です。摩擦があると傾き始めるのが遅くなります。計算に失敗した場合は元の状態を保持します。

描画には `angle()`、`water_level()`、`outflow()` を使います。`poured()` は流出した水の累積体積です。`strikes()` の各衝突を `Strike::blow` で変換し、`Tube::modes()` とともに `audio::ring` に渡します。得られた 48 kHz のモノラル音声を左右に振り分け、`audio::save_wav` で保存します。共鳴は竹筒の壁と空の筒内の空気をモデル化し、減衰には推定値を使います。運動と音声の計算にはそれぞれ CPU の 1 スレッドを使います。

### モジュール構成

<p><picture>
  <source media="(max-width: 600px) and (prefers-color-scheme: dark)" srcset="images/plates/modules-narrow-dark.svg">
  <source media="(max-width: 600px)" srcset="images/plates/modules-narrow-light.svg">
  <source media="(prefers-color-scheme: dark)" srcset="images/plates/modules-dark.svg">
  <img src="images/plates/modules-light.svg" width="100%" alt="モジュールの対応表。行が列を使う。土台、形、動き、音、絵の5群に分かれ、ほとんどの点は自分の群より左にある。">
</picture></p>

行が列を使います。行を横に読むと、そのモジュールが何に依存しているかが分かります。

| モジュール | 責務 |
|---|---|
| `src/main.rs` | CLI コマンド、入力検証、出力ファイル名の決定 |
| `src/backend.rs` | `ComputeBackend` トレイト＆`CpuRayonBackend`（CPU） |
| `src/math.rs` | `Ray`、`Aabb`、決定論的 PCG ハッシュ、2D/3D ノイズ＆fBM、`Vec3SoA` |
| `src/math/portable.rs` | どのプラットフォームでも同じビットを返す `sin`、`cos`、`tan`、`exp`、`powf` |
| `src/camera.rs` | 物理ベース `Camera` と滑らかな `OrbitTrajectory` |
| `src/sdf.rs` | 構成可能な SDF プリミティブ、カプセルの木構造、スムーズブーリアン、スフィアトレーシング、四面体法線、曲率、厚さ、ソフトシャドウ |
| `src/field.rs` | Warp に着想を得た物理フィールド `WindField`、`WaveField`、`CloudField`、SoA `ParticleField` |
| `src/cloth.rs` | 生地のプリセット `Fabric` と XPBD ソルバー `Cloth`（固定点、風の抗力、SDF との接触と摩擦） |
| `src/strand.rs` | 繊維のプリセット `Fiber` と、糸や髪の毛のソルバー `Strands`（固定点、風の抗力、SDF との接触と摩擦） |
| `src/yarn.rs` | 糸 8 本ずつの伸びと曲げを解く非公開のソルバー。布と糸で共用 |
| `src/leaf.rs` | 葉のプリセット `Leaf` と、風の中の薄い板を扱う剛体ソルバー `Leaves`（SDF との接触と摩擦） |
| `src/shishi_odoshi.rs` | 形状のプリセット `Tube` と、水がたまって傾き、空になって石を打つ竹筒のソルバー `ShishiOdoshi`（水の収支、支点まわりの運動、衝突と共鳴） |
| `src/film.rs` | 液体のプリセット `Liquid` と、壁、床、天井を流れて平らになる薄い層のソルバー `Film` |
| `src/subsurface.rs` | 皮膚の色素 `Skin`、多層の拡散ソルバー `Subsurface`、半透明の物体のシェーディング |
| `src/gpu.rs` | feature `wgpu`：ビット照合つきの GPU 選択 `Gpu`、カーネル `Kernel` の実行、ノイズの一括計算、粒子の更新 |
| `src/gpu/*.wgsl` | `u32` またはネイティブの `f32` による正確な演算、ノイズ、粒子の更新、各カーネルの共通の枠組み |
| `src/material.rs` | PBR シェーディング、プロシージャル経年劣化（コンクリート・錆・雪・濡れ砂）、`LightingRig`、空気遠近法 |
| `src/color.rs` | リニア Rec.709 → sRGB パイプライン、AgX 着想フィルムトーンマップ、無彩色 Clay 量子化、三角ディザ |
| `src/render.rs` | ロックステップ `try_render_dual` / `render_dual`、`TimelineSchedule`（1 フレーム Beauty⇔Clay ハードカット）、PNG＆分割出力 |
| `src/audio.rs` | 自然環境音と共鳴モードによる打音の合成、48 kHz 24-bit ステレオ WAV 出力 |
| `src/qa.rs` | Rust ネイティブの整合性／色ズレ／輝度検証と JSON レポート出力 |
| `src/output.rs` | PNG、レポート、WAV を、書き込み完了後に指定の名前へ変更する非公開モジュール |
| `src/scenes/` | すぐ動かせる組み込みシーン（`sunset_pole_clouds`、`snow_shore_macro`） |
| `examples/cloth_drape.rs` | 4 種類の布を球に落とし、所要時間と状態のハッシュを表示して OBJ メッシュを書き出す例 |
| `examples/thread_curtain.rs` | 5 種類の繊維を球に吹きつけ、所要時間と状態のハッシュを表示して Beauty と Clay に描画する例 |
| `examples/typhoon_leaves.rs` | 3 種類の葉を柱のわきへ吹き飛ばし、所要時間と状態のハッシュを表示して Beauty と Clay に描画する例 |
| `examples/shishi_odoshi.rs` | 竹筒に水をためて傾かせて石を打たせ、打撃、所要時間、ハッシュを表示する例。同じシミュレーションから打撃音を合成して WAV に書き出し、水をこぼす様子を Beauty と Clay に描画 |
| `examples/skin_fingers.rs` | 肌の異なる 4 本の指を横からの光で Beauty と Clay に描画する例 |
| `examples/shower_film.rs` | 水、粘液、シャンプーを肌に流し、所要時間と状態のハッシュを表示して Beauty と Clay に描画する例 |
| `examples/gpu_particles.rs` | 粒子を CPU と GPU で進め、所要時間と状態のハッシュを表示し、結果が違えば失敗する例 |
| `examples/render_stages.rs` | 1 つの場面を、距離場から Beauty まで 7 段階で描く例 |
| `examples/figure_data.rs` | 図に使う曲線、等値線、メッシュを公開 API で計算し、JSON に書き出す例 |
| `scripts/qa_diagnostics.py` | OpenCV（`cv2`）定量 QA ＆診断マップ生成スクリプト |
| `scripts/bench.py` | レンダリングのベンチマークと、実行・スレッド数・ビルド間のバイト単位の再現性検査 |
| `docs/figures/build.py` | README とこのガイドの図版と、7段階の絵を描き直すスクリプト |
| `tests/`, `scripts/test_*.py` | Rust 統合テスト、OpenCV とベンチマークの回帰テスト |

### 中核となる不変条件

1. **C1 · 形状**　各サンプルの交差判定は 1 回だけ行います。`SceneFrame::trace_batch` は 1 行の連続するサンプルを受け取り、既定では 1 つずつ `SceneFrame::trace_primary` を呼びます。交差結果は `SceneFrame::shade_pair` が共有します。1 サンプルでは画素中心、4 サンプルでは 2×2 格子、それ以外では基数 2 と 3 の決定論的な Halton 列を使います。
2. **C2 · Clay**　`clay_to_u8` はディザと量子化の後で `[v, v, v]` を書き込み、全画素で `R == G == B` を保証します。
3. **C3 · タイムライン**　`TimelineSchedule::is_clay_frame` はフレームごとに片方のパスだけを選び、混ぜずに切り替えます。
4. **C4 · ハイライト**　`tonemap_agx` は sRGB 変換前に高輝度域を滑らかに圧縮し、`triangular_dither` はグラデーションの縞を抑えます。
5. **C5 · 音声**　決定論的な 2 回の処理で 48 kHz 24-bit ステレオ PCM を正規化します。CLI は一定のメモリ量で環境音を順次生成します。`audio::ring` はモノラル音声全体のバッファを返します。RMS 目標は `-17.0 dBFS`、ピーク上限は `-3.0 dBFS` です。上限を優先するため、組み込みの 30 秒音声の RMS は約 `-20 dBFS` になります。
6. **C6 · 移植可能なビット。** 正弦、指数関数、べき乗には `f32` と `f64` のメソッドではなく `math::portable` を使います。標準のメソッドは C の数学ライブラリを呼び、その丸めは OS やプロセッサで異なります。glibc 2.41 だけを見ても、FMA を備えたプロセッサでは `sinf`、`cosf`、`expf` の計 36 個の入力で結果のビットが変わります。`cargo clippy` はテスト以外での使用をエラーにします。同じライブラリを呼ぶ、または ARM64 で丸めが変わる glam のメソッド（`Quat::from_rotation_z`、`Quat::normalize` など）も対象です。`f32::min` と `f32::max` は、`0.0` と `-0.0` のどちらを返すかが決まっていません。どちらか一方に固定した 2 種類の検証用ビルドは、すべてのテストに合格し、画像と音声も一致しました。

## 6. AI ワークフロー＆オーケストレーションのコツ

### 6.1 階層型マルチエージェント・オーケストレーション

上位のオーケストレーター（Grok Bot、Muse、Dot、Antigravity、MuseWonder など）が演出方針、出力先、CPU の使用上限、合格条件を管理します。Codex や Claude Code には範囲を絞った実装と相互レビューを割り当てます。別の担当者が結果を再現できるよう、コマンド、フレーム番号、レポート、画像を返してもらいます。

### 6.2 OpenCV を使う視覚レビュー

Claude Opus 5.6 などのマルチモーダルモデルに、元の 2 枚、診断マップ 3 枚、電線の取り付け部と波打ち際の等倍画像を渡します。両パスが同じ交差を見逃すと、形状のズレが 0 px でも空が隙間から見えます。共通の欠陥があれば交差バッファを調べます。動画のちらつきは別途作成した深度マップやオプティカルフローでも追跡できます。

### 6.3 段階的な QA と反復

- 4K で 900 フレームを描画する前に、640×360 または 960×540 で 0、270、450、780 フレームと各カットの前後を確認します。
- 共有環境では `CARGO_BUILD_JOBS=2` と `RAYON_NUM_THREADS=2` を設定します。ジョブごとに出力先を分け、Linux では `flock` で重いレンダリングを直列化します。
- 同一条件で `geometry_hash` を比較します。対象は各画素の最初のサンプルのサーフェス ID と、この 2 シーンでは 0.1 mm 単位に丸めた深度です。一致しても、それ以外の変化は検出できません。
- `cargo test --test render serial_and_rayon` で、Rayon の 1、2、4 スレッドによる描画と粒子の更新を逐次実行と比較します。両パスの RGB バッファ、サーフェス ID、丸め前の深度、粒子の位置と速度がビット単位で一致することを確認します。布は `cargo test --test cloth`、糸は `cargo test --test strand`、皮膚は `cargo test --test subsurface`、葉は `cargo test --test leaf`、液膜は `cargo test --test film`、ししおどしは `cargo test --test shishi_odoshi` で同様に確認します。
- `cargo test --features wgpu --test gpu` で、その環境のすべてのアダプタについて GPU カーネルの結果が CPU とビット単位で一致することを確認します。アダプタがなければスキップします。`SYMPLECT3D_REQUIRE_GPU=1` を設定すると、スキップせずに失敗します。
- `NEEDS_FIX` の場合は該当フレームを特定し、回帰テストを追加して再描画します。レポートと等倍画像を確認してから `PASS` にします。

## 7. ロードマップ

- **v0.1.0** では CPU レンダラー、物理フィールド、2 シーン、音声、タイムライン CLI、OpenCV 診断、3 言語のドキュメントを提供します。
- **v0.2.0** では CPU の高速化とビット単位の再現性に取り組みます（[#1](https://github.com/tuzuminami/symplect3d/issues/1)）。
- **以降のリリース** では、布の描画・水風船（[#2](https://github.com/tuzuminami/symplect3d/issues/2)）、皮膚・粘液・液膜（[#3](https://github.com/tuzuminami/symplect3d/issues/3)）、音まで連動するししおどしと組み込みシーンでの葉の利用（[#4](https://github.com/tuzuminami/symplect3d/issues/4)）、`wgpu`/WGSL による GPU カーネルの拡充と GPU での描画（[#5](https://github.com/tuzuminami/symplect3d/issues/5)）を予定しています。流体格子、剛体の接触ソルバー、シーングラフのシリアライズも引き続き予定しています。布、糸、葉のソルバー、皮膚のシェーディング、液膜、音を含むししおどしのシミュレーション、最初の GPU カーネルはすでに `main` で利用できます。

## コントリビューション

Issue とプルリクエストはどなたでも歓迎します。AI を使って作成したものも歓迎します。事前に実行する検査は [CONTRIBUTING.md](../CONTRIBUTING.md) を参照してください。

## ライセンス

MIT License — 詳細は [LICENSE](../LICENSE) を参照してください。
