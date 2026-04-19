# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## プロジェクト概要

`jobworkerp-rs` 用の Whisper 音声認識プラグイン。Candle (Hugging Face の Rust ML フレームワーク) を使用して OpenAI Whisper モデルを実行し、音声ファイルをテキストに変換する。プラグインは動的ライブラリ (`libwhisper_runner.so`) としてビルドされ、jobworkerp-rs の `MultiMethodPluginRunner` インターフェースで読み込まれる。

- **Rust edition**: 2024 (workspace resolver 3)
- **ビルド前提**: `protoc` (Protocol Buffers コンパイラ) が必要
- **git submodule**: `modules/jobworkerp-client`, `modules/candle-wrapper` — 初回は `git submodule update --init --recursive`

## ビルド・テスト・リント

```bash
# CPU-only ビルド
cargo build

# 開発ビルド (Linux/CUDA)
cargo build --features cuda,cudnn,flash-attn

# リリースビルド (Linux/CUDA)
cargo build --release --features cuda,cudnn,flash-attn

# macOS (Metal)
cargo build --features metal

# テスト (--test-threads=1 必須: GPU メモリ競合回避)
cargo test --release -- --test-threads=1                                        # CPU-only
cargo test --release --features cuda,cudnn,flash-attn -- --test-threads=1      # CUDA
cargo test --release --features cuda,cudnn,flash-attn test_name -- --test-threads=1  # 単一テスト

# リント・フォーマット (設定ファイルなし、デフォルトルール)
cargo fmt --all --check    # フォーマットチェック
cargo fmt --all            # フォーマット適用
cargo clippy --all-targets --features cuda,cudnn,flash-attn -- -D warnings
```

### Feature フラグ

- `cuda`: NVIDIA CUDA サポート
- `cudnn`: cuDNN 最適化 (CUDA と併用)
- `flash-attn`: Flash Attention 最適化 (CUDA のみ)
- `metal`: Apple Metal サポート (macOS)
- `accelerate`: Apple Accelerate framework (macOS CPU)
- `mkl`: Intel MKL サポート

## CLI テストツール

```bash
cargo run --release --features cuda,cudnn,flash-attn --bin whisper-test -- --input path/to/audio.mp3
cargo run --release --features cuda,cudnn,flash-attn --bin whisper-test -- \
    --input audio.mp3 --task translate --timestamps true
```

## アーキテクチャ

### ワークスペース構成

- **whisper-runner** — プラグインエントリポイント。FFI (`load_multi_method_plugin` / `free_multi_method_plugin`) と `MultiMethodPluginRunner` トレイト実装。出力は `dylib` + `lib`
- **whisper-lib** — Whisper コアロジック (モデルローダー、セグメント、言語検出)
- **whisper-protobuf** — Protobuf 定義と `prost-build` によるコード生成。全型に `serde` + `schemars` を自動 derive
- **modules/candle-wrapper** — Candle モデルのラッパー (submodule)
- **modules/jobworkerp-client** — jobworkerp gRPC クライアントとプラグイントレイト定義 (submodule)

### プラグインメソッド (MultiMethodPluginRunner)

`WhisperRunnerPlugin` は3つのメソッドを公開:

| メソッド名 | 入力 Proto | 説明 |
|---|---|---|
| `run_with_url` | `UrlArg` | URL/ファイルパスから音声を取得しデコード |
| `run_with_pcm` | `PcmArg` | 生 PCM データ (デフォルト 16kHz mono) をデコード |
| `run_streaming` | `PcmArg` (client stream) | リアルタイムストリーミング認識 (`supports_client_stream = true`) |

### データフロー

1. `load()` — Protobuf 設定 (`WhisperSetting`) でモデルをロード
2. `run()` — メソッド名に応じて音声を受け取り
3. 音声 → リサンプリング (16kHz) → Mel スペクトログラム → Whisper デコード → `WhisperResult` (テキストセグメント列)

### プラットフォーム依存

Cargo.toml の `target.'cfg(...)'.dependencies` で自動切り替え:
- macOS: `metal` feature
- Linux: `cuda`, `cudnn`, `flash-attn` feature

## 環境変数

モデル設定は環境変数または Protobuf 設定で指定:
- `WHISPER_MODEL`: モデル名 (tiny, base, small, medium, large-v2, large-v3 など)
- `WHISPER_USE_CPU`: CPU モードを強制 (true/false)
- `WHISPER_QUANTIZED`: 量子化モデルを使用 (true/false)

## CI/CD

- **ci.yml**: PR/main push 時にビルド・テスト実行。CUDA 環境対応 (nvidia-docker)
- **release.yml**: main push 時にタイムスタンプタグ (`YYYYMMDD_HHMMSS`) を生成し、`libwhisper_runner.so` を xz 圧縮して GitHub Releases に公開
