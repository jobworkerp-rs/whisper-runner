# whisper-plugin

A Whisper speech recognition plugin for [jobworkerp-rs](https://github.com/jobworkerp-rs/jobworkerp-rs). Runs OpenAI Whisper models via [Candle](https://github.com/huggingface/candle) (Hugging Face's Rust ML framework) to transcribe audio files to text. Built as a dynamic library (`libwhisper_runner.so`) loaded through the jobworkerp-rs plugin system.

[日本語版 README](README_ja.md)

## Features

- **15 Whisper model variants** — from `tiny` to `large-v3`, including distilled models
- **3 execution modes** — file/URL input, raw PCM input, and real-time streaming
- **GPU acceleration** — NVIDIA CUDA (with cuDNN / Flash Attention) and Apple Metal
- **99 languages** supported with automatic language detection
- **Streaming transcription** — real-time speech recognition with configurable chunking and alignment policies

## Prerequisites

- **Rust** (edition 2024)
- **protoc** (Protocol Buffers compiler)
- **CUDA toolkit** (optional, for GPU acceleration on Linux)
- **Metal** (optional, for GPU acceleration on macOS)

## Getting Started

```bash
# Clone with submodules
git clone --recursive <repository-url>
cd whisper-plugin

# Or initialize submodules after cloning
git submodule update --init --recursive
```

## Building

```bash
# CPU-only
cargo build

# Linux with CUDA support
cargo build --features cuda,cudnn,flash-attn

# Release build (Linux/CUDA)
cargo build --release --features cuda,cudnn,flash-attn

# macOS with Metal
cargo build --features metal
```

### Feature Flags

| Flag | Description |
|---|---|
| `cuda` | NVIDIA CUDA support |
| `cudnn` | cuDNN optimization (use with `cuda`) |
| `flash-attn` | Flash Attention optimization (CUDA only) |
| `metal` | Apple Metal support (macOS) |
| `accelerate` | Apple Accelerate framework (macOS CPU) |
| `mkl` | Intel MKL support |

## Usage

### As a jobworkerp-rs Plugin

The plugin exposes three methods via the `MultiMethodPluginRunner` interface:

| Method | Input | Description |
|---|---|---|
| `run_with_url` | `UrlArg` | Transcribe from URL or file path |
| `run_with_pcm` | `PcmArg` | Transcribe from raw PCM data (default: 16kHz mono) |
| `run_streaming` | `PcmArg` (client stream) | Real-time streaming transcription |

### CLI Test Tool

```bash
# Basic transcription
cargo run --release --features cuda,cudnn,flash-attn --bin whisper-test -- \
    --input path/to/audio.mp3

# With timestamps and translation
cargo run --release --features cuda,cudnn,flash-attn --bin whisper-test -- \
    --input audio.mp3 --task translate --timestamps true

# Specify language
cargo run --release --features cuda,cudnn,flash-attn --bin whisper-test -- \
    --input audio.mp3 --language ja
```

#### CLI Options

| Option | Default | Description |
|---|---|---|
| `--input` | (required) | Local file path or HTTP(S) URL |
| `--task` | `transcribe` | `transcribe` or `translate` |
| `--timestamps` | `false` | Enable segment-level timestamps |
| `--language` | auto-detect | Language code (e.g., `en`, `ja`, `zh`) |
| `--seed` | `299792458` | Random sampling seed |
| `--n-tracks` | `0` | Track index for multi-track audio |

## Configuration

### Environment Variables

| Variable | Description |
|---|---|
| `WHISPER_MODEL` | Model name (default: `large-v3`) |
| `WHISPER_USE_CPU` | Force CPU mode (`true`/`false`) |
| `WHISPER_QUANTIZED` | Use quantized model (`true`/`false`) |

### Supported Models

| Model | Variants |
|---|---|
| Tiny | `tiny`, `tiny.en` |
| Base | `base`, `base.en` |
| Small | `small`, `small.en` |
| Medium | `medium`, `medium.en` |
| Large | `large`, `large-v2`, `large-v3` (default), `large-v3-turbo` |
| Distilled | `distil-medium.en`, `distil-large-v2`, `distil-large-v3` |

## Testing

```bash
# CPU-only
cargo test --release -- --test-threads=1

# With CUDA
cargo test --release --features cuda,cudnn,flash-attn -- --test-threads=1

# Single test
cargo test --release --features cuda,cudnn,flash-attn test_name -- --test-threads=1
```

> **Note**: `--test-threads=1` is required to avoid GPU memory contention.

## Architecture

```
whisper-plugin/
├── whisper-runner/       # Plugin entry point, FFI exports, MultiMethodPluginRunner impl
├── whisper-lib/          # Core Whisper logic (model loader, segments, language detection)
├── whisper-protobuf/     # Protocol Buffers definitions and prost-build codegen
└── modules/
    ├── candle-wrapper/   # Candle model wrapper (submodule)
    └── jobworkerp-client/# Plugin trait definitions and gRPC client (submodule)
```

### Data Flow

1. `load()` — Load model with `WhisperSetting` (protobuf)
2. `run()` — Receive audio via the selected method
3. Audio → Resample to 16kHz → Mel spectrogram → Whisper decode → `WhisperResult` (text segments)

## License

MIT
