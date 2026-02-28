# ストリーミングWhisper実装計画書

本計画書は `docs/streaming-whisper-spec.md` の設計仕様に基づき、whisper-pluginにリアルタイムストリーミング音声認識機能を実装する手順を定義する。

## 前提条件

- 設計書 `docs/streaming-whisper-spec.md` は完成済み（未解決課題は全て解決済み）
- コード実装は一切存在しない状態から全て新規に構築する

## 実装順序の依存関係

```
Phase 0 (Cargo依存をgit+revに切替) ※完了済み
  → Phase 1-A (Candle修正 → push → rev更新) → Phase 1-B (candle-wrapper)
  → Phase 1-C: Step 7-8 (ヘルパー, alignment heads)
    → Step 9 (HypothesisBuffer) ※並行可
    → Step 10 (AudioBuffer) ※並行可
    → Step 11 (trait定義)
      → Step 12-13 (Policy実装)
        → Phase 2-A (Protobuf)
          → Phase 2-B (StreamingProcessor)
            → Phase 2-C (プラグイン統合)
              → Phase 2-D (テスト)
```

---

## Candle submodule の利用方針

`modules/candle/` は `https://github.com/sutr-app/candle.git` のsubmoduleであり、**ソースコード修正・push用**として利用する。whisper-plugin の Cargo 依存としては直接参照しない（workspace内にcandleのworkspace定義が競合するため）。

**運用フロー**:
1. `modules/candle/` 内でコードを修正
2. 修正を commit し、`https://github.com/sutr-app/candle.git` へ push
3. whisper-plugin の `Cargo.toml` で `rev = "<新commit hash>"` を更新
4. `cargo update` で依存を反映

```toml
# Cargo.toml での依存指定方法（git + rev）
candle-core = { git = "https://github.com/sutr-app/candle.git", rev = "<commit-hash>" }
candle-nn = { git = "https://github.com/sutr-app/candle.git", rev = "<commit-hash>" }
candle-transformers = { git = "https://github.com/sutr-app/candle.git", rev = "<commit-hash>" }
candle-datasets = { git = "https://github.com/sutr-app/candle.git", rev = "<commit-hash>" }
```

---

## Phase 0: Cargo依存切り替え（完了済み）

crates.io v0.9 から `https://github.com/sutr-app/candle.git` への git + rev 依存に切り替え済み。

**検証**: `cargo build --features cuda,cudnn,flash-attn`

---

## Phase 1-A: Candle fork修正（Attention Weights返却）

**対象ファイル**: `modules/candle/candle-transformers/src/models/whisper/model.rs`

既存メソッドは変更しない。新メソッドのみ追加。

### Step 1: MultiHeadAttention に `forward_with_attn_weights()` 追加

- `qkv_attention_with_weights()` — 既存 `qkv_attention()` と同じ計算で `w`（softmax後）も返す
- `forward_with_attn_weights()` — KVキャッシュ処理は既存 `forward()` と同一、`qkv_attention_with_weights()` を使用
- 戻り値: `Result<(Tensor, Tensor)>` — `(output, w: (batch, n_head, seq_len, source_len))`

### Step 2: ResidualAttentionBlock に `forward_with_cross_attn_weights()` 追加

- self-attentionは既存 `forward()` を使用
- cross-attentionのみ `forward_with_attn_weights()` を呼んでweightsを取得
- 戻り値: `Result<(Tensor, Option<Tensor>)>`

### Step 3: TextDecoder に `forward_with_cross_attn()` 追加

- `alignment_layer_indices: &[usize]` で指定した層のみ `forward_with_cross_attn_weights()` を呼ぶ
- それ以外は既存 `forward()` を使用
- 戻り値: `Result<(Tensor, Vec<(usize, Tensor)>)>` — `(output, [(layer_idx, weights)])`

### Step 4: candle submodule commit + push + Cargo.toml rev更新

1. `modules/candle/` 内で修正を commit
2. `git push origin main` で `sutr-app/candle.git` に push
3. `Cargo.toml` の `rev = "..."` を新しいcommit hashに更新
4. `cargo update` で依存を反映
5. `cargo build --features cuda,cudnn,flash-attn` でビルド確認

---

## Phase 1-B: candle-wrapper修正

**対象ファイル**: `modules/candle-wrapper/src/whisper.rs`

### Step 5: WhisperWrapper に `decoder_forward_with_cross_attn()` 追加

```rust
pub fn decoder_forward_with_cross_attn(
    &mut self, x: &Tensor, xa: &Tensor, flush: bool,
    alignment_layer_indices: &[usize],
) -> candle_core::Result<(Tensor, Vec<(usize, Tensor)>)>
```

- `Whisper(m)`: `m.decoder.forward_with_cross_attn()` を呼ぶ
- `QWhisper(_)`: `Err(candle_core::Error::Msg(...))` を返す

### Step 6: candle-wrapper submodule commit

---

## Phase 1-C: whisper-lib 新規モジュール

**新規ディレクトリ**: `whisper-lib/src/whisper/streaming/`

### 依存方向の解決

`StreamingProcessor`（whisper-lib）は`WhisperRunModel`（whisper-runner）を直接参照できない。`whisper-lib` に trait を定義し `WhisperRunModel` が実装する:

```rust
// whisper-lib/src/whisper/streaming/mod.rs
pub trait WhisperModelForStreaming: Send + Sync {
    fn encoder_forward(&mut self, mel: &Tensor, flush: bool) -> Result<Tensor>;
    fn decoder_forward(&mut self, x: &Tensor, xa: &Tensor, flush: bool) -> Result<Tensor>;
    fn decoder_forward_with_cross_attn(&mut self, x: &Tensor, xa: &Tensor, flush: bool,
        alignment_layer_indices: &[usize]) -> Result<(Tensor, Vec<(usize, Tensor)>)>;
    fn decoder_final_linear(&self, x: &Tensor) -> Result<Tensor>;
    fn reset_kv_cache(&mut self);
    fn config(&self) -> &Config;
}
```

`StreamingProcessor` は `Arc<RwLock<dyn WhisperModelForStreaming>>` を受け取る。

### Step 7: 共通ヘルパー関数の抽出

**新規ファイル**: `whisper-lib/src/whisper/token_utils.rs`

`whisper-runner/src/whisper.rs` Decoder::new() (行105-155) から抽出:
- `build_suppress_tokens(config, tokenizer, timestamps, device) -> Result<Tensor>`
- `resolve_special_tokens(tokenizer) -> Result<SpecialTokens>`

**再利用対象**: `Decoder::new()` と `StreamingProcessor::new()` の両方から使用

### Step 8: alignment_heads テーブル

**新規ファイル**: `whisper-lib/src/whisper/streaming/alignment_heads.rs`

- WhisperLiveKit の `_ALIGNMENT_HEADS` テーブルをRust移植
- `get_alignment_heads(model_name: &str) -> Option<Vec<(usize, usize)>>`
- フォールバック: decoder最終半分の層の全ヘッド

### Step 9: HypothesisBuffer（GPU不要、ユニットテスト可能）

**新規ファイル**: `whisper-lib/src/whisper/streaming/hypothesis_buffer.rs`

- `HypothesisBuffer`, `StreamingToken` 構造体
- `insert()`, `flush()`, `flush_with_confidence()`, `flush_all()`, `pop_committed()`, `get_buffer()`
- LCPマッチングアルゴリズム、n-gram重複排除

### Step 10: StreamingAudioBuffer + StreamingResampler

**新規ファイル**: `whisper-lib/src/whisper/streaming/audio_buffer.rs`

- `StreamingResampler`: `MyResampler`（`whisper-runner/src/audio/resample.rs`）ベース、`reset()`なし、pendingバッファ付き
- `StreamingAudioBuffer`: `VecDeque<f32>`ベース、`append_pcm()`, `get_mel_tensor()`, `trim_before()`, `content_frames()`, `duration()`
- Mel変換は `whisper-lib/src/whisper/audio.rs` の `log_mel_spectrogram_()` を使用

### Step 11: StreamingPolicy trait + StreamingOutput

**新規ファイル**: `whisper-lib/src/whisper/streaming/mod.rs`

- `StreamingPolicy` trait: `should_stop()`, `commit_tokens()`, `name()`
- `StreamingOutput`, `StreamingSegment` 構造体
- `WhisperModelForStreaming` trait（上述）
- モジュール宣言

### Step 12: AlignAttPolicy

**新規ファイル**: `whisper-lib/src/whisper/streaming/align_att.rs`

- alignment heads抽出 → z-score正規化 → メディアンフィルタ(窓幅7) → ヘッド間平均 → argmax停止判定
- メディアンフィルタ: CPU上のVec計算で実装（attention weightsは小テンソル）
- `commit_tokens()`: `flush_all()` で全確定（LCPマッチング不要）

### Step 13: LocalAgreementPolicy

**新規ファイル**: `whisper-lib/src/whisper/streaming/local_agreement.rs`

- `should_stop()`: 常に `Ok(false)`
- `commit_tokens()`: `flush_with_confidence(threshold)` を呼ぶ

---

## Phase 2-A: Protobuf定義

### Step 14: language.proto 新規作成

**新規ファイル**: `whisper-protobuf/protobuf/whisper/language.proto`

`url_arg.proto` のnested Language enumをトップレベルに切り出し。

### Step 15: 既存proto修正

- `url_arg.proto`: nested Language enum 削除、`import "whisper/language.proto";` 追加
- `pcm_arg.proto`: 同上

### Step 16-17: streaming proto 新規作成

- `streaming_arg.proto`: WhisperStreamingArg（`import "whisper/language.proto";`）
- `streaming_result.proto`: WhisperStreamingResult（`bool is_final = 4;` 含む）+ WhisperStreamingSegment

### Step 18: whisper_setting.proto 修正

- `StreamingPolicy` enum, `BufferTrimmingMode` enum, `StreamingConfig` message 追加
- `WhisperSetting` にフィールド10: `optional StreamingConfig streaming = 10;`

### Step 19: build.rs 修正 + Rust型名変更対応

- `whisper-protobuf/build.rs`: language.proto, streaming_arg.proto, streaming_result.proto を追加
- `whisper-runner/src/lib.rs`: `whisper_arg::Language::Auto` → `Language::Auto`
- `whisper-runner/src/main.rs`: 同上

---

## Phase 2-B: StreamingProcessor

### Step 20: WhisperRunModel に WhisperModelForStreaming trait 実装

**ファイル**: `whisper-runner/src/runner.rs`

`WhisperRunModel` の既存メソッド + 新規 `decoder_forward_with_cross_attn()` proxy で trait を実装。

### Step 21: StreamingProcessor 実装

**新規ファイル**: `whisper-lib/src/whisper/streaming/processor.rs`

設計書セクション5.6のprocess_chunkフロー通りに実装:
- `new()`: policy フォールバック判定（QWhisperの場合 `decoder_forward_with_cross_attn` がErrを返すので probe で判定）
- `decode_streaming()`: greedy decode (temperature=0固定)
- `process_chunk()`, `finish()`, `reset()`, `append_pcm()`
- バッファトリミング（Segment/Sentence モード）

---

## Phase 2-C: プラグイン統合

### Step 22: WhisperRunnerPlugin 拡張

**ファイル**: `whisper-runner/src/lib.rs`

追加フィールド:
```rust
streaming_processor: Option<StreamingProcessor>,
feed_rx: Option<tokio::sync::mpsc::Receiver<Vec<u8>>>,
stream_finished: bool,
```

追加定数: `const METHOD_RUN_STREAMING: &str = "run_streaming";`

実装するメソッド:
1. `supports_feed()` — `using == Some(METHOD_RUN_STREAMING)` のみ true
2. `feed_data_proto()` — streaming_arg.proto を返す
3. `setup_feed_channel()` — `mpsc::channel(32)` 生成
4. `begin_stream()` — StreamingProcessor初期化 + 初回PCM追加
5. `receive_stream()` — feedチャネルから `recv().await` + `process_chunk()` + finish時 `is_final=true`
6. `cancel()` — feed_rx drop + state reset
7. `collect_stream()` — 全セグメント集約、`is_final=true`
8. `method_proto_map()` — `run_streaming` エントリ追加 (`output_type: Both`, `need_feed: true`, `feed_data_proto: Some(...)`)
9. `run()` — `METHOD_RUN_STREAMING` 分岐追加（`run_streaming_batch()`）

---

## Phase 2-D: テスト

### Step 23: ユニットテスト（GPU不要）

- `hypothesis_buffer.rs`: LCPマッチング、n-gram重複排除、flush_all
- `align_att.rs`: 停止判定ロジック
- `audio_buffer.rs`: StreamingResampler（一括vs分割比較）、VecDeque trim_before
- `token_utils.rs`: suppress_tokens計算

```bash
cargo test -p whisper-lib -- --test-threads=1
```

### Step 24: 結合テスト（GPU必要）

- E2Eストリーミングフロー（mpscチャネルモック）
- cancel()テスト
- バッチ処理との精度比較

```bash
cargo test --release --features cuda,cudnn,flash-attn -- --test-threads=1
```

---

## 検証方法

1. Phase 0完了後: `cargo build --features cuda,cudnn,flash-attn` でビルド成功
2. Phase 1完了後: Candle Whisper の既存テストがパス（新メソッド追加のみで既存コード未変更）
3. Phase 2-A完了後: `cargo build` でprotobuf再生成成功、既存テストがパス
4. Phase 2-B+C完了後: ストリーミングユニットテスト全パス
5. 最終: `cargo run --release --features cuda,cudnn,flash-attn --bin whisper-test -- --input audio.mp3` で既存バッチ処理の回帰なし確認

---

## 主要な設計判断

| 判断事項 | 決定 | 根拠 |
|---------|------|------|
| Candle依存 | git+rev依存（sutr-app/candle.git） | submoduleは修正・push用、path依存はworkspace競合のため不可 |
| 依存方向 | whisper-libにtrait定義 | whisper-lib→whisper-runnerの依存逆転を回避 |
| Tokenizer共有 | Clone（Arcなし） | 内部Arc参照でcloneコスト低、クレート境界問題回避 |
| メディアンフィルタ | CPU Vec計算 | Candleに未実装、attention weightsは小テンソル |
| QWhisperのAlignAtt | エラー返却→LocalAgreementフォールバック | 量子化モデルはattention weights非対応 |
