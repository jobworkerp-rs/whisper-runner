# whisper-plugin

[jobworkerp-rs](https://github.com/jobworkerp-rs/jobworkerp-rs) 用の Whisper 音声認識プラグイン。[Candle](https://github.com/huggingface/candle) (Hugging Face の Rust ML フレームワーク) を使用して OpenAI Whisper モデルを実行し、音声ファイルをテキストに変換します。動的ライブラリ (`libwhisper_runner.so`) としてビルドされ、jobworkerp-rs のプラグインシステムで読み込まれます。

[English README](README.md)

## 特徴

- **15種類の Whisper モデル** — `tiny` から `large-v3` まで、蒸留モデルも対応
- **3つの実行モード** — ファイル/URL入力、生PCM入力、リアルタイムストリーミング
- **GPU アクセラレーション** — NVIDIA CUDA (cuDNN / Flash Attention) および Apple Metal
- **99言語**に対応、自動言語検出付き
- **ストリーミング認識** — チャンキングとアライメントポリシーを設定可能なリアルタイム音声認識

## 前提条件

- **Rust** (edition 2024)
- **protoc** (Protocol Buffers コンパイラ)
- **CUDA toolkit** (オプション、Linux での GPU アクセラレーション用)
- **Metal** (オプション、macOS での GPU アクセラレーション用)

## セットアップ

```bash
# submodule を含めてクローン
git clone --recursive <repository-url>
cd whisper-plugin

# クローン後に submodule を初期化する場合
git submodule update --init --recursive
```

## ビルド

```bash
# CPU のみ
cargo build

# Linux (CUDA サポート)
cargo build --features cuda,cudnn,flash-attn

# リリースビルド (Linux/CUDA)
cargo build --release --features cuda,cudnn,flash-attn

# macOS (Metal)
cargo build --features metal
```

### Feature フラグ

| フラグ | 説明 |
|---|---|
| `cuda` | NVIDIA CUDA サポート |
| `cudnn` | cuDNN 最適化 (`cuda` と併用) |
| `flash-attn` | Flash Attention 最適化 (CUDA のみ) |
| `metal` | Apple Metal サポート (macOS) |
| `accelerate` | Apple Accelerate framework (macOS CPU) |
| `mkl` | Intel MKL サポート |

## 使い方

### jobworkerp-rs プラグインとして

`MultiMethodPluginRunner` インターフェースで3つのメソッドを公開:

| メソッド | 入力 | 説明 |
|---|---|---|
| `run_with_url` | `UrlArg` | URL またはファイルパスから音声を取得しデコード |
| `run_with_pcm` | `PcmArg` | 生 PCM データをデコード (デフォルト: 16kHz mono) |
| `run_streaming` | `PcmArg` (client stream) | リアルタイムストリーミング認識 |

### CLI テストツール

```bash
# 基本的な文字起こし
cargo run --release --features cuda,cudnn,flash-attn --bin whisper-test -- \
    --input path/to/audio.mp3

# タイムスタンプ付き翻訳
cargo run --release --features cuda,cudnn,flash-attn --bin whisper-test -- \
    --input audio.mp3 --task translate --timestamps true

# 言語を指定
cargo run --release --features cuda,cudnn,flash-attn --bin whisper-test -- \
    --input audio.mp3 --language ja
```

#### CLI オプション

| オプション | デフォルト | 説明 |
|---|---|---|
| `--input` | (必須) | ローカルファイルパスまたは HTTP(S) URL |
| `--task` | `transcribe` | `transcribe` (文字起こし) または `translate` (翻訳) |
| `--timestamps` | `false` | セグメントレベルのタイムスタンプを有効化 |
| `--language` | 自動検出 | 言語コード (例: `en`, `ja`, `zh`) |
| `--seed` | `299792458` | ランダムサンプリングのシード値 |
| `--n-tracks` | `0` | マルチトラック音声のトラックインデックス |

## 設定

### 環境変数

| 変数 | 説明 |
|---|---|
| `WHISPER_MODEL` | モデル名 (デフォルト: `large-v3`) |
| `WHISPER_USE_CPU` | CPU モードを強制 (`true`/`false`) |
| `WHISPER_QUANTIZED` | 量子化モデルを使用 (`true`/`false`) |

### 対応モデル

| モデル | バリエーション |
|---|---|
| Tiny | `tiny`, `tiny.en` |
| Base | `base`, `base.en` |
| Small | `small`, `small.en` |
| Medium | `medium`, `medium.en` |
| Large | `large`, `large-v2`, `large-v3` (デフォルト), `large-v3-turbo` |
| Distilled | `distil-medium.en`, `distil-large-v2`, `distil-large-v3` |

## テスト

```bash
# CPU のみ
cargo test --release -- --test-threads=1

# CUDA 使用
cargo test --release --features cuda,cudnn,flash-attn -- --test-threads=1

# 単一テスト実行
cargo test --release --features cuda,cudnn,flash-attn test_name -- --test-threads=1
```

> **注意**: GPU メモリ競合を避けるため `--test-threads=1` が必須です。

## アーキテクチャ

```
whisper-plugin/
├── whisper-runner/       # プラグインエントリポイント、FFI エクスポート、MultiMethodPluginRunner 実装
├── whisper-lib/          # Whisper コアロジック (モデルローダー、セグメント、言語検出)
├── whisper-protobuf/     # Protocol Buffers 定義と prost-build コード生成
└── modules/
    ├── candle-wrapper/   # Candle モデルラッパー (submodule)
    └── jobworkerp-client/# プラグイントレイト定義と gRPC クライアント (submodule)
```

### データフロー

1. `load()` — `WhisperSetting` (protobuf) でモデルをロード
2. `run()` — 選択されたメソッドに応じて音声を受け取り
3. 音声 → 16kHz にリサンプリング → Mel スペクトログラム → Whisper デコード → `WhisperResult` (テキストセグメント列)

## ライセンス

MIT
