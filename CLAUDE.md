# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## プロジェクト概要

`jobworkerp-rs` 用の Whisper 音声認識プラグイン。Candle (Hugging Face の Rust ML フレームワーク) を使用して OpenAI Whisper モデルを実行し、音声ファイルをテキストに変換する。プラグインは動的ライブラリ (`.so`) としてビルドされ、jobworkerp-rs のプラグインシステムで読み込まれる。

## ビルドコマンド

```bash
# CPU-only ビルド
cargo build

# 開発ビルド (Linux/CUDA)
cargo build --features cuda,cudnn,flash-attn

# リリースビルド (Linux/CUDA)
cargo build --release --features cuda,cudnn,flash-attn

# macOS (Metal)
cargo build --features metal
```

### Feature フラグ

- `cuda`: NVIDIA CUDA サポート
- `cudnn`: cuDNN 最適化 (CUDA と併用)
- `metal`: Apple Metal サポート (macOS)
- `flash-attn`: Flash Attention 最適化 (CUDA のみ)
- `accelerate`: Apple Accelerate framework (macOS CPU)
- `mkl`: Intel MKL サポート

## テスト

```bash
# CPU-only テスト実行
cargo test --release -- --test-threads=1

# 全テスト実行 (CUDA)
cargo test --release --features cuda,cudnn,flash-attn -- --test-threads=1

# 単一テスト実行
cargo test --release --features cuda,cudnn,flash-attn test_name -- --test-threads=1
```

**注意**: Whisper モデルのテストは GPU メモリを大量に使用するため `--test-threads=1` が必須。

## CLI テストツール

```bash
# 環境変数でモデル設定後、音声ファイルをデコード
cargo run --release --features cuda,cudnn,flash-attn --bin whisper-test -- --input path/to/audio.mp3

# タイムスタンプ付きで翻訳
cargo run --release --features cuda,cudnn,flash-attn --bin whisper-test -- \
    --input audio.mp3 --task translate --timestamps true
```

## アーキテクチャ

```
whisper-plugin/
├── whisper-runner/     # プラグインエントリポイントと PluginRunner 実装
│   └── src/
│       ├── lib.rs      # load_plugin(), free_plugin() - プラグイン FFI
│       ├── runner.rs   # WhisperRunModel - モデル実行ロジック
│       ├── whisper.rs  # Decoder - デコード処理
│       └── audio/      # 音声入力処理とリサンプリング
├── whisper-lib/        # Whisper コアロジック
│   └── src/whisper/
│       ├── model.rs    # WhisperLoaderImpl - モデルローダー
│       ├── segment.rs  # セグメント (字幕区間) 構造体
│       └── multilingual.rs  # 言語検出
├── whisper-protobuf/   # Protocol Buffers 定義
│   └── protobuf/whisper/
│       ├── whisper_setting.proto  # ワーカー設定
│       ├── url_arg.proto          # ジョブ引数
│       └── whisper_result.proto   # 結果出力
└── modules/
    ├── candle-wrapper/ # Candle モデルのラッパー
    │   └── src/
    │       ├── whisper.rs  # WhisperWrapper
    │       ├── loader.rs   # モデルダウンロード・キャッシュ
    │       └── models.rs   # ModelWrapper enum
    └── jobworkerp-client/  # jobworkerp gRPC クライアント (git submodule)
```

### データフロー

1. `PluginRunner::load()` - Protobuf で設定を受け取りモデルをロード
2. `PluginRunner::run()` - 音声 URL/パスを受け取り Whisper でデコード
3. 音声ファイル → リサンプリング (16kHz) → Mel スペクトログラム → Whisper → テキストセグメント

### プラットフォーム依存

Cargo.toml の `target.'cfg(...)'.dependencies` で自動切り替え:
- macOS: `metal` feature が有効
- Linux: `cuda`, `cudnn`, `flash-attn` feature が有効

## 環境変数

モデル設定は環境変数または Protobuf 設定で指定:
- `WHISPER_MODEL`: モデル名 (tiny, base, small, medium, large-v2, large-v3 など)
- `WHISPER_USE_CPU`: CPU モードを強制 (true/false)
- `WHISPER_QUANTIZED`: 量子化モデルを使用 (true/false)

## git submodule

`modules/jobworkerp-client` と `modules/candle-wrapper` は submodule:

```bash
git submodule update --init --recursive
```
