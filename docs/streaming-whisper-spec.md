# リアルタイムストリーミング Whisper 設計書

## 1. 概要

本設計書は、whisper-plugin にリアルタイムストリーミング音声認識機能を追加するための要件と設計方針を定める。

**前提**: 本設計書は、MultiMethodPluginRunner移行（`docs/multi-method-migration-plan.md`）が完了済みであることを前提とする。現在のプラグインは `MultiMethodPluginRunner` トレイトを実装し、`run_with_url` / `run_with_pcm` の2メソッドを提供している。

### 1.1 背景

現在の whisper-plugin は音声ファイル全体（またはPCMデータ全体）を受け取り、30秒チャンク単位でバッチ処理する。リアルタイムに音声を受け取りながら逐次的にテキストを出力する機能は存在しない。

### 1.2 参考文献

- **Simul-Whisper** (arXiv:2406.10052): Whisperのcross-attention weightsを活用したストリーミングASR。Attention-Guided Decodingにより、ファインチューニングなしでストリーミング化を実現
- **SimulStreaming** (arXiv:2506.17077): AlignAttポリシーとWhisper-Streamingを統合し、無制限長音声の同時処理を実現
- **WhisperLiveKit** (GitHub): 上記研究のPython実装。LocalAgreement PolicyおよびSimulStreamingの両方をサポート

### 1.3 目標

- 音声ストリームを逐次受け取り、低遅延（目標: 1-2秒）でテキストを出力
- 確定テキストと暫定テキストを明確に区別
- 主要対象言語は日本語（多言語モデルの安定動作が必須）
- 既存のバッチ処理機能との共存（後方互換性維持）
- Candle (Rust) での実装（Python依存なし）

## 2. 採用するストリーミング方式

### 2.1 方式比較と選定

| 方式 | 概要 | WER (30秒英語) | WER (多言語) | レイテンシー |
|------|------|----------------|-------------|------------|
| **LocalAgreement** | 連続2回の推論結果のLCPを確定 | 23.7% | 45%+, baseモデルで不安定 (34-1037%) | やや高い（2チャンク分の遅延） |
| **AlignAtt** | Cross-Attention Weightsで停止位置を決定 | 5.3% | 40%, 安定 | 低い（1チャンク分） |

出典: WhisperLiveKit BENCHMARK.md (mlx-whisper base, 30秒3話者テスト)

**注意**: 上記ベンチマークはmacOS上のmlx-whisperによるもの。CUDA+Candleでの推論とは計算特性が異なるため、WER・レイテンシーの絶対値は参考値として扱い、実装後に本環境でのベンチマークを別途実施する。

**AlignAtt方式を採用する。**

理由:
1. **日本語がメインターゲット**: LocalAgreementは多言語環境で不安定（baseモデルでhallucinationループ、WER変動34-1037%）。日本語のような非ラテン文字言語ではリスクが高い
2. **WER差が大きい**: 同一条件でLocalAgreement 23.7% vs AlignAtt 5.3%（英語30秒テスト）。4.5倍の差は実用上無視できない
3. **Candle修正が限定的**: fork済みの`modules/candle`を修正するため上流への影響なし。`MultiHeadAttention`にAttention Weights返却メソッドの追加（1-2日の工数）
4. **LocalAgreementの既知の問題**: ストリーム終了時の文末重複（LCP artifact）、確定遅延

**LocalAgreementもフォールバックとして実装する**: AlignAttが使えない場合（量子化モデルなど）の代替手段。`StreamingPolicy` traitで抽象化し、実行時に切り替え可能にする。

### 2.2 AlignAtt方式のアルゴリズム

Simul-Whisper論文 (arXiv:2406.10052) とWhisperLiveKit (`simul_whisper.py`) に基づく:

```
1. 音声チャンク到着 → バッファに追加
2. バッファ全体をEncoder Forward → audio_features (1, N_frames, d_model)
3. デコーディングループ:
   a. Decoder Forward（トークン1つずつ生成）
   b. Cross-Attention Weightsを取得（alignment headsのみ）
   c. 正規化 → メディアンフィルタ(窓幅7) → 平均化
   d. 最大Attention位置 = argmax(attn[:, -1, :])
   e. 停止判定: N_frames - argmax < threshold (12フレーム ≈ 240ms)
      → 停止: 現在の音声末尾に到達したと判断
4. 確定テキスト: 停止前に生成されたトークン列
5. 暫定テキスト: まだ確定されていないトークン（次チャンクで再評価）
```

### 2.3 Alignment Heads

Whisperモデルにはcross-attentionの特定のヘッドが音声-テキストの時間アライメントに適している（alignment heads）。モデルごとに定義済み:

```
tiny:    base85エンコード済みバイナリで定義
base:    同上
small:   同上
medium:  同上
large-v2: 同上
large-v3: 同上
```

WhisperLiveKit (`whisper/__init__.py:41-56`) の `_ALIGNMENT_HEADS` テーブルに全モデルの定義がある。これをRustに移植する。

カスタムモデルの場合は、WhisperLiveKitの `scripts/determine_alignment_heads.py` に相当する処理で動的に算出するか、設定で指定する。alignment headsが不明な場合のフォールバック: デコーダ最終半分の層の全ヘッドを使用する（WhisperLiveKit `docs/default_and_custom_models.md:77` の記載に基づく）。

### 2.4 LocalAgreement Policy（フォールバック）

AlignAttが使用できない場合のフォールバック:

```
T=0: 音声バッファ [0s..1s] → 推論 → 仮説 H₀ = "こんにちは"
T=1: 音声バッファ [0s..2s] → 推論 → 仮説 H₁ = "こんにちは世界"
     LCP(H₀, H₁) = "こんにちは" → 確定: "こんにちは", 暫定: "世界"
```

**既知の制約（使用時は受容すること）:**
- ストリーム終了時の文末重複
- 多言語 + 小モデルでのhallucination
- 確定まで2チャンク分の遅延

## 3. アーキテクチャ

### 3.1 コンポーネント配置

ストリーミングのドメインロジックは `whisper-lib` に配置する。`whisper-runner` にはプラグインFFI統合のみを残す。既存の `MultiMethodPluginRunner` 実装（`run_with_url` / `run_with_pcm`）は変更せず、新メソッド `run_streaming` を追加する形で拡張する。

```
whisper-lib/src/whisper/
├── streaming/
│   ├── mod.rs                 # モジュール定義、StreamingPolicy trait
│   ├── align_att.rs           # AlignAttPolicy（Attention-Guided停止判定）
│   ├── local_agreement.rs     # LocalAgreementPolicy（LCPフォールバック）
│   ├── hypothesis_buffer.rs   # HypothesisBuffer（テキスト確定/暫定分離）
│   ├── audio_buffer.rs        # StreamingAudioBuffer（PCM蓄積・Mel変換）
│   ├── processor.rs           # StreamingProcessor（統合制御）
│   └── alignment_heads.rs     # モデル別alignment heads定義
├── model.rs                   # 既存: WhisperLoaderImpl
├── segment.rs                 # 既存: Segment, DecodingResult
├── multilingual.rs            # 既存: 言語検出
└── audio.rs                   # 既存: Mel計算

modules/candle/candle-transformers/src/models/whisper/
├── model.rs                   # 変更: Attention Weights返却対応
└── (他は変更なし)

whisper-runner/src/
├── streaming.rs               # プラグインFFI統合のみ（セッション管理、Protobufエンコード）
└── (既存ファイルは変更最小限)

whisper-protobuf/protobuf/whisper/
├── streaming_arg.proto        # 新規
└── streaming_result.proto     # 新規
```

**配置の理由:**
- `HypothesisBuffer`, `StreamingAudioBuffer`, `AlignAttPolicy` はWhisperドメインロジックであり、プラグイン固有ではない
- `whisper-runner`はdylibとしてビルドされるため、他クレートから依存できない。ストリーミングロジックを別コンテキスト（CLIツール、Webサーバー等）で再利用するために`whisper-lib`に置く
- `HypothesisBuffer`はWhisperにすら依存しない純粋なアルゴリズムだが、単独クレート化するほどの規模ではないため`whisper-lib`内に収める

### 3.2 データフロー

```
音声チャンク (PCM, 1-3秒単位、begin_stream()（初回）/ FeedToStream RPC（後続）)
    │
    ▼
┌──────────────────────────┐
│  StreamingAudioBuffer    │ ← PCM蓄積、リサンプリング(16kHz)
│  - pcm_buffer: VecDeque  │    VecDequeで先頭除去がVecより効率的
│  - cumulative_offset     │
└─────────┬────────────────┘
          │ min_chunk_size (1秒) に達したら処理
          ▼
┌──────────────────────────┐
│  StreamingProcessor      │ ← 統合制御
│  - Encoder Forward       │
│  - Decoder Forward       │    ← greedy (temperature=0) のみ
│  - トークンごとの確率取得│
└─────────┬────────────────┘
          │ トークン列 + attention weights
          ▼
┌──────────────────────────┐
│  StreamingPolicy         │ ← trait: AlignAtt or LocalAgreement
│  (AlignAttPolicy)        │    cross-attention で停止判定
│  (LocalAgreementPolicy)  │    LCPで確定判定
└─────────┬────────────────┘
          │
          ▼
┌──────────────────────────┐
│  HypothesisBuffer        │ ← テキスト確定/暫定分離
│  - committed tokens      │
│  - buffer (前回仮説)     │
│  - new (今回仮説)        │
└─────────┬────────────────┘
          │
          ▼
┌──────────────────────────┐
│  StreamingOutput         │
│  - new_confirmed_segments│ ← 今回新たに確定したセグメント（差分）
│  - tentative_text        │ ← 暫定テキスト
│  - current_offset        │ ← 処理済み時間
└──────────────────────────┘
```

## 4. Candle修正仕様

### 4.1 MultiHeadAttention: Attention Weights返却

`modules/candle/candle-transformers/src/models/whisper/model.rs`

既存の`forward()`は変更せず、新メソッドを追加:

```rust
impl MultiHeadAttention {
    // 既存: 変更なし
    fn forward(...) -> Result<Tensor> { ... }

    // 新規: Attention Weightsも返却
    fn forward_with_attn_weights(
        &mut self,
        x: &Tensor,
        xa: Option<&Tensor>,
        mask: Option<&Tensor>,
        flush_cache: bool,
    ) -> Result<(Tensor, Tensor)> {
        // forward()と同じロジック
        let (k, v) = ...; // 既存と同じKVキャッシュ処理
        let (wv, w) = self.qkv_attention_with_weights(&q, &k, &v, mask)?;
        let out = self.out.forward(&wv)?;
        Ok((out, w))  // w: (batch, n_head, seq_len, source_len)
    }

    // 新規: Attention Weightsを保持するqkv_attention
    fn qkv_attention_with_weights(
        &self,
        q: &Tensor, k: &Tensor, v: &Tensor,
        mask: Option<&Tensor>,
    ) -> Result<(Tensor, Tensor)> {
        // 既存のqkv_attention()と同じ計算
        let w = candle_nn::ops::softmax_last_dim(&qk)?;
        let wv = w.matmul(&v)?
            .transpose(1, 2)?
            .flatten_from(2)?;
        Ok((wv, w))  // wも返す
    }
}
```

### 4.2 ResidualAttentionBlock: Cross-Attention Weights伝搬

```rust
impl ResidualAttentionBlock {
    // 既存: 変更なし
    fn forward(...) -> Result<Tensor> { ... }

    // 新規: cross-attention weightsを返却
    fn forward_with_cross_attn_weights(
        &mut self,
        x: &Tensor,
        xa: Option<&Tensor>,
        mask: Option<&Tensor>,
        flush_kv_cache: bool,
    ) -> Result<(Tensor, Option<Tensor>)> {
        let attn = self.attn
            .forward(&self.attn_ln.forward(x)?, None, mask, flush_kv_cache)?;
        let mut x = (x + attn)?;
        let cross_attn_weights = if let Some((attn, ln)) = &mut self.cross_attn {
            let (ca_out, ca_weights) = attn.forward_with_attn_weights(
                &ln.forward(&x)?, xa, None, flush_kv_cache
            )?;
            x = (&x + ca_out)?;
            Some(ca_weights)
        } else {
            None
        };
        let mlp = self.mlp_linear2.forward(
            &self.mlp_linear1.forward(&self.mlp_ln.forward(&x)?)?.gelu()?,
        )?;
        Ok(((&x + mlp)?, cross_attn_weights))
    }
}
```

### 4.3 TextDecoder: 指定層のAttention Weights収集

```rust
impl TextDecoder {
    // 既存: 変更なし
    pub fn forward(...) -> Result<Tensor> { ... }

    // 新規: alignment heads のcross-attention weightsを収集
    pub fn forward_with_cross_attn(
        &mut self,
        x: &Tensor,
        xa: &Tensor,
        flush_kv_cache: bool,
        alignment_layer_indices: &[usize],  // 収集対象の層インデックス
    ) -> Result<(Tensor, Vec<(usize, Tensor)>)> {
        let last = x.dim(D::Minus1)?;
        let token_embedding = self.token_embedding.forward(x)?;
        let positional_embedding = self.positional_embedding.narrow(0, 0, last)?;
        let mut x = token_embedding.broadcast_add(&positional_embedding)?;
        let mut cross_attn_weights = Vec::new();

        for (i, block) in self.blocks.iter_mut().enumerate() {
            if alignment_layer_indices.contains(&i) {
                let (out, ca_w) = block.forward_with_cross_attn_weights(
                    &x, Some(xa), Some(&self.mask), flush_kv_cache
                )?;
                x = out;
                if let Some(w) = ca_w {
                    cross_attn_weights.push((i, w));
                }
            } else {
                x = block.forward(&x, Some(xa), Some(&self.mask), flush_kv_cache)?;
            }
        }
        Ok((self.ln.forward(&x)?, cross_attn_weights))
    }
}
```

### 4.4 WhisperWrapper: 対応メソッド追加

`modules/candle-wrapper/src/whisper.rs` の `WhisperWrapper` enum に対応メソッドを追加:

```rust
impl WhisperWrapper {
    // 新規
    pub fn decoder_forward_with_cross_attn(
        &mut self,
        x: &Tensor,
        xa: &Tensor,
        flush: bool,
        alignment_layer_indices: &[usize],
    ) -> candle_core::Result<(Tensor, Vec<(usize, Tensor)>)> {
        match self {
            Self::Whisper(m) => m.decoder.forward_with_cross_attn(
                x, xa, flush, alignment_layer_indices
            ),
            Self::QWhisper(_) => {
                // 量子化モデルはAttention Weights非対応
                // → LocalAgreementにフォールバック
                Err(candle_core::Error::Msg(
                    "cross-attention weights not available for quantized models".into()
                ))
            }
        }
    }
}
```

## 5. 主要コンポーネント仕様

### 5.1 StreamingPolicy trait

```rust
/// ストリーミングポリシーの抽象化
pub trait StreamingPolicy {
    /// デコーディングステップ後の停止判定
    /// Returns: true = このチャンクのデコーディング完了
    fn should_stop(
        &mut self,
        step: usize,
        cross_attn_weights: Option<&Tensor>,
        content_frames: usize,
    ) -> Result<bool>;

    /// 仮説トークン列から確定/暫定を分離
    fn commit_tokens(
        &mut self,
        hypothesis_buffer: &mut HypothesisBuffer,
        new_tokens: Vec<StreamingToken>,
        offset: f64,
    ) -> Result<Vec<StreamingToken>>;

    /// ポリシー名（ログ・設定用）
    fn name(&self) -> &str;
}
```

### 5.2 AlignAttPolicy

```rust
pub struct AlignAttPolicy {
    /// alignment heads: (layer_index, head_index) のリスト
    alignment_heads: Vec<(usize, usize)>,
    /// 停止判定の閾値（フレーム数）。デフォルト: 12 (≈240ms)
    stop_threshold_frames: usize,
    /// メディアンフィルタの窓幅。デフォルト: 7
    median_filter_width: usize,
}

impl StreamingPolicy for AlignAttPolicy {
    fn should_stop(
        &mut self,
        _step: usize,
        cross_attn_weights: Option<&Tensor>,
        content_frames: usize,
    ) -> Result<bool> {
        // cross_attn_weights は Vec<(layer_idx, Tensor)> から収集済み。
        // 各 Tensor の shape: (batch=1, n_head, seq_len, source_len)
        //   - seq_len: 現在までのデコードステップ数
        //   - source_len: Encoder出力のフレーム数（パディング後の30秒分 = 1500フレーム）
        let weights = cross_attn_weights
            .ok_or_else(|| anyhow!("AlignAtt requires cross-attention weights"))?;

        // 1. alignment headsのみ抽出
        //    alignment_heads: Vec<(layer_index, head_index)> から、
        //    対応する層のテンソルを探し、dim=1 から head_index を select
        //    → 各ヘッドの shape: (1, seq_len, source_len)
        //    → stack して shape: (n_alignment_heads, seq_len, source_len)

        // 2. 正規化（各ヘッド内で z-score: (w - mean) / std、dim=2 方向）

        // 3. メディアンフィルタ (窓幅7, dim=2 方向: source_len軸に沿って適用)
        //    各ヘッド・各トークンの attention 分布を平滑化

        // 4. ヘッド間平均 (dim=0 で mean)
        //    → shape: (seq_len, source_len)

        // 5. 最後のトークンの最大attention位置
        //    最終行（seq_len-1）を取り出し、content_frames 範囲内で argmax
        //    content_frames はパディング前の実音声フレーム数
        let most_attended = argmax(processed_weights[seq_len-1, :content_frames])?;

        // 6. 停止判定: 最大attention位置が音声末尾の近くにあるか
        Ok(content_frames - most_attended < self.stop_threshold_frames)
    }

    fn commit_tokens(
        &mut self,
        hypothesis_buffer: &mut HypothesisBuffer,
        new_tokens: Vec<StreamingToken>,
        offset: f64,
    ) -> Result<Vec<StreamingToken>> {
        // AlignAtt: should_stop() で停止した位置より前のトークンは全て確定。
        // LCPマッチング（flush()）は不要。停止位置が音声末尾到達を保証するため、
        // 1回の推論結果を直接確定できる。
        hypothesis_buffer.insert(new_tokens, offset);
        Ok(hypothesis_buffer.flush_all())
    }

    fn name(&self) -> &str { "align_att" }
}
```

### 5.3 LocalAgreementPolicy

```rust
pub struct LocalAgreementPolicy {
    /// 高確率トークン即確定の閾値。None=無効
    /// デフォルト: None (0.0 → 無効)。Python (WhisperLiveKit) と同じくデフォルト無効。
    /// 有効化するとデコーダのwarm-up期に不安定な断片が即座にcommitされ、
    /// テキスト重複が発生するため注意（セクション17.1参照）。
    confidence_threshold: Option<f32>,
}

impl StreamingPolicy for LocalAgreementPolicy {
    fn should_stop(&mut self, _step: usize, _: Option<&Tensor>, _: usize) -> Result<bool> {
        // LocalAgreement: EOTまたはmax_tokensで自然停止
        Ok(false)
    }

    fn commit_tokens(
        &mut self,
        hypothesis_buffer: &mut HypothesisBuffer,
        new_tokens: Vec<StreamingToken>,
        offset: f64,
    ) -> Result<Vec<StreamingToken>> {
        hypothesis_buffer.insert(new_tokens, offset);
        hypothesis_buffer.flush_with_confidence(self.confidence_threshold)
    }

    fn name(&self) -> &str { "local_agreement" }
}
```

### 5.4 StreamingAudioBuffer

```rust
pub struct StreamingAudioBuffer {
    /// 蓄積されたPCMデータ (16kHz, mono, f32)
    /// VecDequeでtrim_before()の先頭除去がVecより効率的（Vecは全要素の前詰めが必要だがVecDequeはhead pointerのシフトで実現）
    pcm_buffer: VecDeque<f32>,
    /// バッファ先頭の絶対時間（秒）
    buffer_time_offset: f64,
    /// ストリーミング対応リサンプラー（入力が16kHz以外の場合）
    /// セッション全体で1インスタンスを保持し、チャンク間のフィルタ状態を維持
    resampler: Option<StreamingResampler>,
    /// 初回チャンクで確定したサンプルレート（セッション内変更不可）
    input_sample_rate: Option<u32>,
    /// Melフィルタ
    mel_filters: &'static [f32],
    n_mels: usize,
    device: Arc<Device>,
}
```

**インターフェース:**

| メソッド | 説明 |
|----------|------|
| `append_pcm(&mut self, pcm: &[f32], sample_rate: u32) -> Result<()>` | PCMチャンクを追加。必要に応じてリサンプリング。初回のsample_rateを記録し、以降異なるレートはエラー |
| `get_mel_tensor(&self) -> Result<Tensor>` | 現在のバッファ全体からMelテンソルを生成（30秒パディング含む） |
| `content_frames(&self) -> usize` | **パディング前**の実コンテンツのMelフレーム数。計算式: `pcm_buffer.len() / HOP_LENGTH`（`HOP_LENGTH=160`、`log_mel_spectrogram_()` 内の `n_len = samples.len() / fft_step` と同値）。**注意**: `get_mel_tensor()`が返すテンソルは30秒分（`N_FRAMES=3000`）にパディングされるため、テンソルの3次元目のサイズとは異なる。AlignAttの停止判定では**このパディング前の値**（実音声が占めるフレーム範囲）を使用する。本仕様書内の全ての `content_frames` はこの定義を指す |
| `trim_before(&mut self, time: f64)` | 指定時刻より前の音声を削除。`VecDeque::drain(..n)`を使用。VecDequeの先頭からのdrainはhead pointerのシフトで実現され、Vecの先頭削除（全要素の前詰め O(total_len)）より効率的 |
| `duration(&self) -> f64` | 現在のバッファ長（秒）。`pcm_buffer.len() as f64 / SAMPLE_RATE as f64` |
| `buffer_time_offset(&self) -> f64` | バッファ先頭の絶対時間 |

**バッファ管理方針:**
- バッファは最大30秒分保持（Whisperエンコーダの制約）
- `buffer_trimming_sec`（デフォルト15秒）を超過した場合、確定済みテキストに対応する音声を削除
- 削除時は`buffer_time_offset`を更新
- PCMチャンクのサイズに制限なし（内部で蓄積するため）。詳細はセクション7.2参照

### 5.5 HypothesisBuffer

連続する推論結果を比較し、確定テキストと暫定テキストを分離する。

```rust
pub struct HypothesisBuffer {
    /// 確定済みトークン（バッファ内）
    committed_in_buffer: Vec<StreamingToken>,
    /// 前回の仮説（未確定）
    buffer: Vec<StreamingToken>,
    /// 今回の仮説
    new: Vec<StreamingToken>,
    /// 最後に確定したトークンの終了時刻
    last_committed_time: f64,
}

pub struct StreamingToken {
    pub text: String,
    pub start: f64,
    pub end: f64,
    pub probability: f32,  // トークン確率 (softmax後)
}
```

**インターフェース:**

| メソッド | 説明 |
|----------|------|
| `insert(&mut self, new_tokens: Vec<StreamingToken>, offset: f64)` | 新しい推論結果を挿入。committed_in_bufferとのn-gramマッチングで重複排除 |
| `flush(&mut self) -> Vec<StreamingToken>` | LCPに基づき確定トークンを返却 |
| `flush_with_confidence(&mut self, threshold: Option<f32>) -> Vec<StreamingToken>` | LCP + 高確率即確定（warm-upガード付き: `committed_in_buffer`が空の間はconfidence commitを抑制。セクション17.1参照） |
| `pop_committed(&mut self, time: f64)` | 指定時刻以前の確定トークンを除去 |
| `get_buffer(&self) -> &[StreamingToken]` | 暫定トークンを取得 |
| `flush_all(&mut self) -> Vec<StreamingToken>` | ストリーム終了時: 残りの全トークンを確定 |

### 5.6 StreamingProcessor

```rust
pub struct StreamingProcessor {
    /// Whisperモデル（Arc<RwLock<WhisperRunModel>>経由で共有）
    /// バッチ処理（run_with_url/run_with_pcm）と同じモデルインスタンスを使用する。
    /// concurrency=1のため同時アクセスは発生しない。
    /// 推論時に write() ロックを取得し、WhisperRunModel 内の WhisperWrapper を使用する。
    model: Arc<RwLock<WhisperRunModel>>,
    /// 音声バッファ
    audio_buffer: StreamingAudioBuffer,
    /// 仮説バッファ
    hypothesis_buffer: HypothesisBuffer,
    /// ストリーミングポリシー
    policy: Box<dyn StreamingPolicy>,
    /// トークナイザー
    tokenizer: Tokenizer,
    /// suppress tokensマスク
    suppress_tokens: Tensor,
    /// 処理パラメータ
    config: StreamingConfig,
    /// 特殊トークンID群
    special_tokens: SpecialTokens,
    /// alignment heads の層インデックス（AlignAtt用）
    alignment_layer_indices: Vec<usize>,
    /// 言語トークン（lang=AUTO時は初回process_chunk()で検出、それ以外は初期化時に設定）
    /// セッション内で固定。
    language_token: Option<u32>,
}
```

**既存Decoderとの関係:**

`StreamingProcessor`はデコードロジックを内部に直接持ち、既存の`Decoder`（`whisper-runner/src/whisper.rs`）は使用しない。理由:

1. 既存`Decoder`はバッチ処理前提（Temperature Fallback、compression_ratio品質チェック等）であり、ストリーミングのgreedy decode（temperature=0固定、トークン確率返却）とは要件が異なる
2. `StreamingProcessor`は`whisper-lib`に配置するが、既存`Decoder`は`whisper-runner`に存在する。依存方向を逆転させたくない
3. 共通部分（suppress_tokens計算、特殊トークンID解決）は`whisper-lib`内にヘルパー関数として切り出し、`Decoder`と`StreamingProcessor`の両方から利用する

**インターフェース:**

| メソッド | 説明 |
|----------|------|
| `new(model: Arc<RwLock<WhisperRunModel>>, tokenizer: Tokenizer, suppress_tokens: Tensor, config: StreamingConfig, policy: Box<dyn StreamingPolicy>) -> Result<Self>` | 初期化。`tokenizer`と`suppress_tokens`は呼び出し元（`WhisperRunModel`）からCloneで渡す（注1参照）。特殊トークンIDは`whisper-lib`のヘルパーから構築 |
| `append_pcm(&mut self, pcm: &[f32], sample_rate: u32) -> Result<()>` | PCMをバッファに追加（推論は実行しない） |
| `process_chunk(&mut self) -> Result<Option<StreamingOutput>>` | バッファに十分な音声があれば推論を実行。`min_chunk_sec`未満なら`None`を返す |
| `finish(&mut self) -> Result<StreamingOutput>` | ストリーム終了。残りのバッファを全て確定。バッファが空（全音声が確定済み）の場合は `StreamingOutput { new_confirmed_segments: vec![], tentative_text: String::new(), current_offset: self.current_offset }` を返す（推論は実行しない） |
| `reset(&mut self)` | 状態をリセット（新規ストリーム開始用） |

**注1: Tokenizer/suppress_tokensのClone方式について**

`tokenizer`と`suppress_tokens`は`Decoder`（`whisper-runner`）も同じものを保持しているが、`Arc`共有ではなくCloneで渡す設計とする:

- `tokenizers::Tokenizer`は`#[derive(Clone)]`実装済み。内部の主要コンポーネント（`ModelWrapper`等）はArcベースのため、cloneコストは参照カウント増加程度
- `Tensor::clone()`もCandleのArcベースストレージにより参照カウント増加のみ（GPUメモリ追加確保なし）
- `StreamingProcessor`（`whisper-lib`）と`Decoder`（`whisper-runner`）は別クレート。Arc共有は依存方向の問題を招く
- `concurrency=1`のためArc+Lockのオーバーヘッドは不要

**`process_chunk`の処理フロー:**

```
1.  if audio_buffer.duration() < config.min_chunk_sec:
      return None  // not enough audio yet
2.  mel = audio_buffer.get_mel_tensor()  // 30秒パディング含む
3.  content_frames = audio_buffer.content_frames()
4.  let mut model_guard = self.model.write()  // Arc<RwLock<WhisperRunModel>> のwriteロック取得
5.  model_guard.reset_kv_cache()
6.  audio_features = model_guard.encoder_forward(&mel, true)  // flush=true: エンコーダのKVキャッシュをリセット
6a. // 言語自動検出 (lang=AUTO かつ初回process_chunk時のみ)
    if self.language_token.is_none() && self.config.lang == AUTO:
      self.language_token = Some(detect_language(&audio_features, &model_guard))
      // 検出結果はセッション全体で固定（以降のprocess_chunkで再検出しない）
      // 注意: 初回チャンクが短い（< 3秒）場合は検出精度が低下する可能性がある。
      //       min_chunk_sec >= 2.0 の設定を推奨。
7.  decode_streaming(audio_features, content_frames):
      let max_tokens = model.config().max_target_positions / 2  // 既存Decoder::decode()と同一
      tokens = [SOT, LANG, TASK, NO_TIMESTAMPS]
      for step in 0..max_tokens:
        let flush = (step == 0)  // 最初のステップのみflush=true（デコーダKVキャッシュはステップ5でリセット済み）
        if policy == AlignAtt:
          (ys, cross_attn) = model_guard.decoder_forward_with_cross_attn(
            tokens, audio_features, alignment_layer_indices, flush)
        else:
          ys = model_guard.decoder_forward(tokens, audio_features, flush)
          cross_attn = None
        logits = model_guard.decoder_final_linear(ys)
        logits += suppress_tokens
        next_token = argmax(logits)  // greedy, temperature=0
        token_prob = softmax(logits)[next_token]  // トークン確率
        if next_token == EOT: break
        if policy.should_stop(step, cross_attn, content_frames): break
        tokens.push(next_token)
8.  drop(model_guard)  // ロック解放
9.  token_list = tokens_to_streaming_tokens(tokens, probs)
10. confirmed = policy.commit_tokens(hypothesis_buffer, token_list, offset)
11. tentative = hypothesis_buffer.get_buffer()
12. trim_audio_if_needed()
13. return Some(StreamingOutput { new_confirmed_segments: confirmed, tentative, offset })
```

### 5.7 StreamingOutput

```rust
pub struct StreamingOutput {
    /// 今回新たに確定したセグメント（差分のみ）
    pub new_confirmed_segments: Vec<StreamingSegment>,
    /// 暫定テキスト（次回の推論で変わる可能性がある）
    pub tentative_text: String,
    /// 処理済み絶対時間（秒）
    pub current_offset: f64,
    /// ストリーム最終結果フラグ。finish()後の結果でtrueが設定される
    pub is_final: bool,
}

pub struct StreamingSegment {
    pub start: f64,
    pub duration: f64,
    pub text: String,
}
```

### 5.8 ストリーミング用greedy decode

ストリーミング用のgreedy decodeロジックは`StreamingProcessor`（`whisper-lib`内）の内部メソッドとして実装する。既存の`Decoder`（`whisper-runner/src/whisper.rs`）には追加しない（セクション5.6「既存Decoderとの関係」参照）。

```rust
impl StreamingProcessor {
    /// ストリーミング用greedy decode。Temperature Fallbackなし。
    /// トークンごとの確率を返す。AlignAtt使用時はcross-attention weightsも返す。
    fn decode_streaming(
        &mut self,
        audio_features: &Tensor,
        content_frames: usize,
    ) -> Result<(Vec<u32>, Vec<f32>)> {
        // temperature=0 固定
        // トークンごとにsoftmax(logits)[next_token]を記録
        // policy.should_stop()による停止判定
        // EOTまたはmax_tokensで停止
    }
}
```

**既存`Decoder::decode()`との差分:**
- Temperature Fallbackなし（遅延防止）
- トークンごとの確率(`Vec<f32>`)を返却（`StreamingToken::probability`用）
- 品質チェック（compression_ratio, avg_logprob）なし
- AlignAtt使用時は`decoder_forward_with_cross_attn()`を呼び出しcross-attention weightsを取得

## 6. Protobuf定義

### 6.0 Language enum の共通化

`Language` enumは現在 `url_arg.proto`（`WhisperArg`内）と `pcm_arg.proto`（`WhisperPcmArg`内）にnested enumとして重複定義されている。`streaming_arg.proto` を追加すると3重定義になるため、トップレベルの `language.proto` に切り出す。

**新規ファイル: `whisper-protobuf/protobuf/whisper/language.proto`**

```protobuf
// language.proto
syntax = "proto3";
package whisper;

// Language enum shared across WhisperArg, WhisperPcmArg, WhisperStreamingArg.
enum Language {
  AUTO = 0; // auto detect
  EN = 1;
  ZH = 2;
  DE = 3;
  ES = 4;
  RU = 5;
  KO = 6;
  FR = 7;
  JA = 8;
  // ... (既存の url_arg.proto / pcm_arg.proto と同一の全言語定義)
}
```

**既存protoの修正:**

- `url_arg.proto`: nested `enum Language` を削除し、`import "whisper/language.proto";` を追加。フィールド型を `Language lang = 5;`（トップレベル参照）に変更
- `pcm_arg.proto`: 同上。nested `enum Language` を削除し、importに変更
- `streaming_arg.proto`: nested `enum Language` を定義せず、`import "whisper/language.proto";` で参照

**バイナリ互換性**: nested enum（`message内`）からトップレベルenumへの移動でも、フィールド番号とenum値が同一であればワイヤフォーマットは変わらない（proto3ではenumはvarint）。既存のシリアライズ済みデータとの互換性は維持される。

**Rust側の型名変更:**

nested enumからトップレベルenumへの移動により、生成されるRust型名が変更される:

| 変更前 | 変更後 |
|--------|--------|
| `whisper_arg::Language::Auto` | `Language::Auto` |
| `whisper_pcm_arg::Language::Auto` | `Language::Auto` |

影響箇所:
- `whisper-runner/src/lib.rs:311` — `whisper_arg::Language::Auto` → `Language::Auto`
- `whisper-runner/src/lib.rs:360` — `whisper_pcm_arg::Language::Auto` → `Language::Auto`
- `whisper-runner/src/main.rs:58` — `whisper_arg::Language::Auto` → `Language::Auto`

**`build.rs`への追加:**

`whisper-protobuf/build.rs` の `prost_build` 設定に `language.proto` を追加する。

### 6.1 ストリーミング入力

```protobuf
// streaming_arg.proto
syntax = "proto3";
package whisper;

import "whisper/language.proto";

message WhisperStreamingArg {
  // PCMデータチャンク。ストリーミングモードでは1秒程度の細切れPCMが
  // 連続するジョブとして逐次送信される。非ストリーミングモードでは
  // 全体のPCMデータを一度に渡す。サイズ制約はセクション7.6参照。
  bytes pcm_data = 1;
  // サンプルレート。デフォルト: 16000。セッション内で変更不可。
  optional uint32 sample_rate = 2;
  // チャンネル数。デフォルト: 1。ステレオ入力はモノに変換される。
  optional uint32 channels = 3;
  // ビット深度。16 (i16) または 32 (f32)。デフォルト: 16。
  optional uint32 bits_per_sample = 4;
  // 言語指定。AUTO = 自動検出。既存の WhisperArg / WhisperPcmArg と同一のenum型。
  Language lang = 5;
  // reserved 6: is_finalはFeedToStreamRequest.is_finalで制御されるため
  // WhisperStreamingArgには含めない（セクション7.10.2参照）
  reserved 6;
}
```

**注意**: `task`（Transcribe/Translate）と`timestamps`はジョブ引数ではなく`WhisperSetting`（ワーカー設定）で指定する。これは既存の`run_with_url`/`run_with_pcm`と同じ設計。ストリーミングセッション中にtaskを変更することはできない。

### 6.2 ストリーミング出力

```protobuf
// streaming_result.proto
syntax = "proto3";
package whisper;

message WhisperStreamingResult {
  // 今回新たに確定したセグメント（差分のみ、追記専用）
  repeated WhisperStreamingSegment new_confirmed_segments = 1;
  // 暫定テキスト（次の更新で変わる可能性がある）
  string tentative_text = 2;
  // 処理済み時間位置（秒）
  double current_offset = 3;
  // ストリーム最終結果フラグ。finish()後の結果でtrueが設定される。
  // クライアントはこのフラグでデータレベルで最終結果を区別できる。
  bool is_final = 4;
}

message WhisperStreamingSegment {
  double start = 1;
  double duration = 2;
  string text = 3;
}
```

### 6.3 ストリーミング設定

既存の`WhisperSetting`を拡張する:

```protobuf
message WhisperSetting {
  // 既存フィールド（変更なし）:
  //   optional string model = 1;   // モデル名
  //   bool use_cpu = 2;            // CPU強制
  //   bool quantized = 3;          // 量子化モデル
  //   Task task = 4;               // Transcribe or Translate（ストリーミングにも適用）
  //   bool timestamps = 5;         // タイムスタンプモード（ストリーミングでは無視される。
  //                                // 理由: ストリーミングではセグメント単位のstart/durationを
  //                                // StreamingSegmentで返すため、Whisperの内部タイムスタンプ
  //                                // トークンは使用しない。NO_TIMESTAMPSを常に付与する）

  // ストリーミング設定（フィールド番号10: 既存フィールド1-5との衝突を回避）
  optional StreamingConfig streaming = 10;
}

// ストリーミングポリシー。proto3 enum 0がデフォルト → ALIGN_ATT がデフォルト。
enum StreamingPolicy {
  ALIGN_ATT = 0;       // AlignAtt方式（Attention-Guided Decoding）
  LOCAL_AGREEMENT = 1; // LocalAgreement方式（フォールバック用）
}

// バッファトリミングモード。proto3 enum 0がデフォルト → SEGMENT がデフォルト。
enum BufferTrimmingMode {
  // 確定セグメント単位でトリミング。確定済みセグメントの最後のトークンの
  // 終了時刻より前の音声をバッファから削除する。シンプルで安定。
  SEGMENT = 0;
  // 文末記号（句点「。」、ピリオド「.」、感嘆符「!」、疑問符「?」等）を
  // 含むセグメントの終了時刻でトリミング。文単位での処理が適切な場合に使用。
  // 文末記号が出現しない場合はSEGMENTモードと同じ動作にフォールバック。
  SENTENCE = 1;
}

message StreamingConfig {
  // 最小チャンクサイズ（秒）。デフォルト: 1.0
  double min_chunk_sec = 1;
  // バッファトリミング閾値（秒）。デフォルト: 15.0
  double buffer_trimming_sec = 2;
  // ストリーミングポリシー。デフォルト: ALIGN_ATT（enum 0）
  StreamingPolicy policy = 3;
  // AlignAtt停止閾値（フレーム数）。デフォルト: 12
  uint32 align_att_stop_threshold = 4;
  // 高確率即確定閾値（LocalAgreement用）。0.0=無効。デフォルト: 0.95
  float confidence_threshold = 5;
  // バッファトリミングモード。デフォルト: SEGMENT（enum 0）
  BufferTrimmingMode buffer_trimming_mode = 6;
}
```

**proto3ゼロ値のデフォルト適用:**

proto3ではフィールドが未設定の場合、型のゼロ値（`0`, `0.0`, `""`）が返される。`StreamingConfig`の各フィールドにはアプリケーション層で以下のデフォルト値を適用する:

| フィールド | ゼロ値 | 適用するデフォルト値 | 条件 |
|-----------|--------|---------------------|------|
| `min_chunk_sec` | `0.0` | `1.0` | `<= 0.0` の場合 |
| `buffer_trimming_sec` | `0.0` | `15.0` | `<= 0.0` の場合 |
| `policy` | `ALIGN_ATT (0)` | `ALIGN_ATT` | enum 0がデフォルトのため追加処理不要 |
| `align_att_stop_threshold` | `0` | `4` | `== 0` の場合 |
| `confidence_threshold` | `0.0` | `0.0`（無効） | Python (WhisperLiveKit) 互換のデフォルト。`> 0.0` で有効化（例: `0.95`）。有効化時はwarm-upガード付き（セクション17.1参照）。Rust側の `LocalAgreementPolicy.confidence_threshold: Option<f32>` に対応: `<= 0.0` → `None`, `> 0.0` → `Some(value)` |
| `buffer_trimming_mode` | `SEGMENT (0)` | `SEGMENT` | enum 0がデフォルトのため追加処理不要 |

**proto再生成の手順と影響範囲:**

`WhisperSetting`へのフィールド追加に伴い、protobuf再生成が必要となる:

1. **変更ファイル**: `whisper-protobuf/protobuf/whisper/whisper_setting.proto`（`StreamingConfig`追加）
2. **新規ファイル**: `language.proto`（セクション6.0）、`streaming_arg.proto`（セクション6.1）、`streaming_result.proto`（セクション6.2）
3. **`whisper-protobuf/build.rs`**: 上記4ファイルを`prost_build`の入力に追加
4. **再生成**: `cargo build` で `prost_build` が自動的に全protoを再生成。`serde::Serialize`/`serde::Deserialize`/`schemars::JsonSchema` deriveは`build.rs`の`type_attribute`設定で自動適用される

**後方互換性**: proto3ではフィールド追加は後方互換。`WhisperSetting`のフィールド1-5は変更なし。フィールド10に`StreamingConfig`を追加するため番号衝突なし。既存の`run_with_url`/`run_with_pcm`は`streaming`フィールドを参照しないため影響なし。既存バイナリは新フィールドを無視してデコード可能。

## 7. プラグインインターフェースとPCMチャンク入力仕様

### 7.1 jobworkerp-rsストリーミングモデルの概要

jobworkerp-rsでは、ジョブ実行時に`StreamingType`を選択できる（参照: `STREAMING.md`）:

| StreamingType | 実行メソッド | 結果配信 |
|---------------|-------------|----------|
| `None` (デフォルト) | `run()` | 単一の`JobResult` |
| `Response` | `begin_stream()` → `receive_stream()` ループ | `ResultOutputItem`のストリーム（Data → End） |
| `Internal` | `begin_stream()` → `receive_stream()` ループ | ストリーム + `collect_stream()`で集約 |

ストリーミングモードでは:
1. `begin_stream(arg, metadata, using)` が呼ばれてPCMチャンクを受け取り、処理を開始
2. `receive_stream()` が繰り返しポーリングされ、`Some(Vec<u8>)` で逐次結果を返す
3. `receive_stream()` が `Ok(None)` を返すとストリーム終了

プラグインの`method_proto_map()`で各メソッドの`output_type`を設定する:
- `StreamingOutputType::NonStreaming` (0): `run()`のみ
- `StreamingOutputType::Streaming` (1): `begin_stream()`/`receive_stream()`のみ
- `StreamingOutputType::Both` (2): どちらでも呼べる

### 7.2 シングルトンモードでのストリーミング設計

本ストリーミング機能は `concurrency=1` + `use_static=true` のシングルトンモードでのみ利用される前提で設計する。

**シングルトンモードの特性:**
- プラグインインスタンスが1つだけプーリングされ、全ジョブで再利用される
- `concurrency=1`により同時実行なし。GPU排他が保証される
- `self`のフィールドがジョブをまたいで永続する → `StreamingProcessor`をステートフルに保持可能

**スレッドモデル:**
- `MultiMethodPluginRunner`トレイトの`begin_stream()`と`receive_stream()`はともに`&mut self`を取る
- jobworkerp-rsは`concurrency=1`のワーカーに対し、1つのジョブ内で`begin_stream()` → `receive_stream()`ループを**同一スレッドで順次呼び出す**
- ストリーミングセッション中は他のジョブ（バッチ処理含む）は実行されない。モデルロックの競合は発生しない
- `concurrency > 1`でのストリーミング利用は**未サポート**（複数セッションの同時処理はフェーズ3で検討）

**jobworkerp-rsの制約: 1ジョブ = 1つの `begin_stream()`/`receive_stream()` サイクル。**

`concurrency=1` では、ストリーミングジョブの `receive_stream()` ループが `Ok(None)` を返すまで次のジョブは実行されない。そのため「複数ジョブでPCMチャンクを逐次投入する」設計は成立しない。

**解決策: jobworkerp-rsの `FeedToStream` RPCを使用する。**

jobworkerp-rsは実行中のストリーミングジョブにデータを投入する `FeedToStream` RPCをサポートしている（参照: `STREAMING.md`, `PLUGIN_DEVELOPMENT.md`）。この機構を利用する:

- `setup_feed_channel()` が `begin_stream()` 前に呼ばれ、プラグインは `mpsc::Sender` を返す
- `begin_stream()` で初回PCMチャンクを受け取りストリーミングセッションを初期化
- クライアントは `FeedToStream` RPCで後続PCMチャンクを投入。データは `mpsc` チャネル経由でプラグインに届く
- `receive_stream()` で `recv().await` によりfeedデータの到着をブロッキング待機し、推論結果を返す
- `is_final=true` のfeedで `Sender` がdropされ、`recv().await` が `None` を返すことでfeed終了を検知

### 7.3 Whisperストリーミングメソッドの設計

新しいメソッド `run_streaming` を追加する。`output_type`は`Both`とし、非ストリーミング実行（`run()`）とストリーミング実行（`begin_stream()`/`receive_stream()`）の両方に対応する。

#### 7.3.1 メソッド定義

```rust
const METHOD_RUN_STREAMING: &str = "run_streaming";

// method_proto_map() に追加
map.insert(
    METHOD_RUN_STREAMING.to_string(),
    MethodSchema {
        args_proto: include_str!("../../whisper-protobuf/protobuf/whisper/streaming_arg.proto")
            .to_string(),
        result_proto: include_str!(
            "../../whisper-protobuf/protobuf/whisper/streaming_result.proto"
        )
        .to_string(),
        description: Some(
            "Streaming transcription from PCM data".to_string(),
        ),
        output_type: StreamingOutputType::Both.into(),
        // FeedToStream support
        need_feed: true,
        feed_data_proto: Some(
            include_str!("../../whisper-protobuf/protobuf/whisper/streaming_arg.proto")
                .to_string(),
        ),
    },
);
```

**`need_feed: true`**: `FeedToStream` RPCの受け入れを有効化する。`feed_data_proto`にはfeedデータのProtobufスキーマを指定する（`begin_stream()`の引数と同じ`WhisperStreamingArg`形式）。

#### 7.3.2 既存メソッドとの共存

既存の`run_with_url`と`run_with_pcm`は変更しない。`method_proto_map()`は以下の3メソッドを持つ:

| メソッド名 | output_type | need_feed | 入力 | 出力 | 用途 |
|-----------|-------------|-----------|------|------|------|
| `run_with_url` | NonStreaming | - | `WhisperArg` | `WhisperResult` | バッチ処理（URL/ファイル） |
| `run_with_pcm` | NonStreaming | - | `WhisperPcmArg` | `WhisperResult` | バッチ処理（PCM） |
| `run_streaming` | Both | **true** | `WhisperStreamingArg` | `WhisperStreamingResult` | ストリーミング処理（PCM） |

### 7.4 プラグイン内部アーキテクチャ

#### 7.4.1 FeedToStreamデータフロー

jobworkerp-rsの`FeedToStream`機構はchannelベースのpush型設計である:

1. `setup_feed_channel()` が `begin_stream()` **前に**呼ばれ、プラグインは `mpsc::Sender<Vec<u8>>` を返す
2. jobworkerp-rsがSenderを保持し、`FeedToStream` RPCのデータをSender経由でプラグインに転送
3. プラグインはReceiverを保持し、`receive_stream()` 内で `recv().await` でデータ到着を待機する
4. `is_final=true` が送られるとSenderがdropされ、`recv().await` が `None` を返すことでfeed終了を検知

**重要**: feedデータは `Vec<u8>` として届く（protobufバイナリ）。`is_final` フラグはブリッジ層で処理され、プラグインにはSenderのdropとして伝搬する。

#### 7.4.2 プラグイン構造体

```rust
pub struct WhisperRunnerPlugin {
    pub model: Option<Arc<RwLock<WhisperRunModel>>>,
    runtime: Option<tokio::runtime::Runtime>,

    // --- Streaming state (persists across jobs with use_static=true) ---
    streaming_processor: Option<StreamingProcessor>,
    /// FeedToStream用のReceiver。setup_feed_channel()で設定される
    feed_rx: Option<tokio::sync::mpsc::Receiver<Vec<u8>>>,
    /// finish()完了後、次のreceive_stream()でOk(None)を返すためのフラグ
    stream_finished: bool,
}
```

**バッチ処理との排他:** `concurrency=1`のため、ストリーミングセッション中にバッチジョブ（`run_with_url`/`run_with_pcm`）が実行されることはない。セッション終了後にストリーミング状態がリセット（`streaming_processor = None`）されてから、次のジョブ（バッチまたはストリーミング）が受け付けられる。

#### 7.4.3 setup_feed_channel() と supports_feed() の実装

```rust
fn supports_feed(&self, using: Option<&str>) -> bool {
    // None では false を返す。本プラグインは3メソッド（run_with_url, run_with_pcm,
    // run_streaming）を持ち、jobworkerp-rsは必ず using を指定して呼び出す。
    // None で true を返すと feed非対応メソッドで誤動作するリスクがある。
    matches!(using, Some(METHOD_RUN_STREAMING))
}

fn feed_data_proto(&self, _using: Option<&str>) -> Option<String> {
    Some(include_str!(
        "../../whisper-protobuf/protobuf/whisper/streaming_arg.proto"
    ).to_string())
}

fn setup_feed_channel(
    &mut self,
    _using: Option<&str>,
) -> Option<tokio::sync::mpsc::Sender<Vec<u8>>> {
    let (tx, rx) = tokio::sync::mpsc::channel(32);
    self.feed_rx = Some(rx);
    self.stream_finished = false;
    Some(tx)
}
```

#### 7.4.4 begin_stream() の実装

`begin_stream()` は1回だけ呼ばれ、ストリーミングセッションを初期化する。初回PCMチャンクもここで受け取る。`setup_feed_channel()`はこの前に呼ばれ済み。

```rust
fn begin_stream(
    &mut self,
    arg: Vec<u8>,
    _metadata: HashMap<String, String>,
    _using: Option<&str>,
) -> Result<()> {
    // setup_feed_channel() が事前に呼ばれていることを確認
    if self.feed_rx.is_none() {
        return Err(anyhow!("feed channel not initialized: setup_feed_channel() must be called before begin_stream()"));
    }

    // 前のセッションが残っていた場合は破棄して警告
    if self.streaming_processor.is_some() {
        tracing::warn!("Previous streaming session was not properly cleaned up, discarding");
        self.streaming_processor = None;
    }

    let args = WhisperStreamingArg::decode(arg.as_slice())?;

    let pcm_params = validate_and_normalize_pcm_args(
        args.sample_rate, args.channels, args.bits_per_sample, args.pcm_data.len()
    )?;

    // Arc<RwLock<WhisperRunModel>>をclone（参照カウントのみ増加）
    // バッチ処理と同一のモデルインスタンスを共有する
    let model = self.model.clone()
        .ok_or_else(|| anyhow!("model is not loaded"))?;
    let mut processor = StreamingProcessor::new(model, /* config from WhisperSetting */)?;

    // Append first PCM chunk
    let samples = bytes_to_f32_samples(&args.pcm_data, &pcm_params)?;
    processor.append_pcm(&samples, pcm_params.sample_rate)?;

    self.streaming_processor = Some(processor);

    Ok(())
}
```

#### 7.4.5 receive_stream() の実装

`receive_stream()` はjobworkerp-rsからポーリングされる。feedチャネルからPCMデータを `recv().await` でブロッキング待機し、十分な音声が蓄積されたら推論を実行して結果を返す。

```rust
fn receive_stream(&mut self) -> Result<Option<Vec<u8>>> {
    // 2ステップ終了フロー: finish()完了後の次の呼び出しでストリーム終了
    if self.stream_finished {
        self.streaming_processor = None;
        self.feed_rx = None;
        self.stream_finished = false;
        return Ok(None);
    }

    let rt = self.runtime.as_ref()
        .ok_or_else(|| anyhow!("runtime not initialized"))?;

    // Split borrow: self の各フィールドを個別に借用して借用チェッカーの制約を回避
    let rx = self.feed_rx.as_mut()
        .ok_or_else(|| anyhow!("feed channel not initialized"))?;
    let processor = self.streaming_processor.as_mut()
        .ok_or_else(|| anyhow!("streaming processor not initialized"))?;
    let stream_finished = &mut self.stream_finished;

    rt.block_on(async {
        loop {
            // 1. Wait for feed data (blocking)
            match rx.recv().await {
                Some(data) => {
                    // Feed data is WhisperStreamingArg protobuf binary
                    let args = WhisperStreamingArg::decode(data.as_slice())?;
                    if !args.pcm_data.is_empty() {
                        let pcm_params = validate_and_normalize_pcm_args(
                            args.sample_rate, args.channels,
                            args.bits_per_sample, args.pcm_data.len()
                        )?;
                        let samples = bytes_to_f32_samples(
                            &args.pcm_data, &pcm_params
                        )?;
                        processor.append_pcm(&samples, pcm_params.sample_rate)?;
                    }

                    // 2. Run inference if enough audio has accumulated
                    if let Some(output) = processor.process_chunk()? {
                        let result = WhisperStreamingResult::from(output);
                        return Ok(Some(result.encode_to_vec()));
                    }
                    // min_chunk_sec未到達 → 次のfeedを待つ (loopの先頭へ)
                }
                None => {
                    // Sender dropped → is_final was received → finalize
                    let mut final_output = processor.finish()?;
                    final_output.is_final = true;
                    let result = WhisperStreamingResult::from(final_output);
                    *stream_finished = true;
                    return Ok(Some(result.encode_to_vec()));
                    // Next receive_stream() call: stream_finished==true → Ok(None)
                }
            }
        }
    })
}
```

**ビジーループ防止**: `receive_stream()` は `recv().await` でfeedデータの到着までブロッキング待機する。空の `Vec<u8>` を返すことはなく、CPU占有は発生しない。feedデータ到着後、`min_chunk_sec` に到達していれば推論を実行して結果を返し、未到達なら次のfeedを待つ。

**2ステップ終了フロー**: Senderがdropされると `recv().await` が `None` を返す。`finish()` で最終結果を返却し `stream_finished = true` を設定。次の `receive_stream()` 呼び出しで `Ok(None)` を返してストリーム終了する。

#### 7.4.6 非ストリーミングモード（run）

ジョブが`StreamingType::None`で投入された場合、`run(WhisperStreamingArg, metadata, "run_streaming")`が呼ばれる:

```rust
fn run_streaming_batch(&mut self, arg: Vec<u8>) -> Result<Vec<u8>> {
    let args = WhisperStreamingArg::decode(arg.as_slice())?;
    let pcm_params = validate_and_normalize_pcm_args(
        args.sample_rate, args.channels, args.bits_per_sample, args.pcm_data.len()
    )?;
    let samples = bytes_to_f32_samples(&args.pcm_data, &pcm_params)?;

    let model = self.model.clone()
        .ok_or_else(|| anyhow!("model is not loaded"))?;
    let mut processor = StreamingProcessor::new(model, /* config */)?;
    processor.append_pcm(&samples, pcm_params.sample_rate)?;

    // process_chunk() は min_chunk_sec 以上のバッファがある場合にのみ推論を実行する。
    // 全PCMを一括 append_pcm() した場合:
    // - バッファ全体（最大30秒分）に対して1回の推論を実行し Some(output) を返す
    // - 推論後にバッファトリミングが行われ、残りのバッファに対して再度 process_chunk() が
    //   呼ばれるが、トリミング後のバッファが min_chunk_sec 未満なら None を返す
    // - 30秒を超える音声は、バッファトリミングにより複数回の推論に分割される
    // - finish() で残りの未確定バッファを全て確定する
    let mut all_segments = Vec::new();
    let mut last_offset = 0.0;
    while let Some(output) = processor.process_chunk()? {
        all_segments.extend(output.new_confirmed_segments);
        last_offset = output.current_offset;
    }
    let final_output = processor.finish()?;
    all_segments.extend(final_output.new_confirmed_segments);
    last_offset = final_output.current_offset;

    let result = WhisperStreamingResult {
        new_confirmed_segments: all_segments,
        tentative_text: String::new(),
        current_offset: last_offset,
        is_final: true, // non-streaming batch mode: always final
    };
    Ok(result.encode_to_vec())
}
```

### 7.5 ストリーミング処理のシーケンス

```
Client              jobworkerp-rs           WhisperRunnerPlugin
  │                      │                          │
  │                      │── setup_feed_channel() ──→│
  │                      │                          │── create mpsc channel
  │                      │←── Sender ───────────────│   store Receiver
  │                      │   (server holds Sender)   │
  │                      │                          │
  ├─ EnqueueForStream ──→│                          │
  │ (PCM chunk1, ~2sec,  │                          │
  │  streaming=Response)  │                          │
  │                      │── begin_stream(chunk1) ──→│
  │                      │                          │── init StreamingProcessor
  │                      │                          │── append PCM chunk1
  │                      │←── Ok(()) ───────────────│
  │←── stream開始 ───────│   (header: x-job-id-bin)  │
  │    + job_id          │                          │
  │                      │                          │
  │  ┌─ 並行して実行 ──────────────────────────────┐│
  │  │                                              ││
  │  │ [受信側: gRPCストリーム]                       ││
  │  │                   │── receive_stream() ──────→│
  │  │                   │                          │── recv().await (blocking wait)
  │  │                   │                          │   ← chunk from begin_stream
  │  │                   │                          │── process_chunk() (inference)
  │  │←── Data ──────────│←── Some(result) ─────────│
  │  │  (confirmed: "こんにちは"                      │
  │  │   tentative: "世界")                           │
  │  │                   │                          │
  │  │ [送信側: FeedToStream RPC]                     │
  │  ├─ FeedToStream ───→│                          │
  │  │ (job_id, chunk2)  │── tx.send(chunk2) ───────→│  (mpsc channel)
  │  │←── accepted ──────│                          │
  │  │                   │                          │
  │  │                   │── receive_stream() ──────→│
  │  │                   │                          │── recv().await: Some(chunk2)
  │  │                   │                          │── append PCM, process_chunk()
  │  │←── Data ──────────│←── Some(result) ─────────│
  │  │                   │                          │
  │  │   ... (FeedToStream × N, receive_stream × M) ...
  │  │                   │                          │
  │  ├─ FeedToStream ───→│                          │
  │  │ (job_id,          │── drop(Sender) ──────────→│  (is_final=true)
  │  │  is_final=true)   │                          │
  │  │←── accepted ──────│                          │
  │  │                   │                          │
  │  │                   │── receive_stream() ──────→│
  │  │                   │                          │── recv().await: None
  │  │                   │                          │── finish()
  │  │                   │                          │── stream_finished = true
  │  │←── Data ──────────│←── Some(final_result) ───│
  │  │                   │                          │
  │  │                   │── receive_stream() ──────→│
  │  │                   │                          │── stream_finished==true
  │  │←── End(None) ─────│←── Ok(None) ─────────────│  reset state
  │  │                   │                          │
  │  └──────────────────────────────────────────────┘│
```

**注意:**
- `FeedToStream` RPCと`receive_stream()`は異なるgRPCコネクションから並行して動作する
- `receive_stream()` は `recv().await` でfeedデータの到着をブロッキング待機する。空の `Vec<u8>` を返さないため、CPUビジーループは発生しない
- `is_final=true` のfeedではSenderがdropされ、`recv().await` が `None` を返すことでfeed終了を検知する
- 終了は2ステップで行われる: (1) `finish()` → 最終結果を `Some(final_result)` で返却、(2) 次の `receive_stream()` で `stream_finished==true` を検知し `Ok(None)` を返してストリーム終了

### 7.6 PCM入力の制約

`WhisperStreamingArg.pcm_data`として送信されるPCMデータには以下の制約がある:

#### 7.6.1 バイトアラインメント

| bits_per_sample | channels | フレームサイズ | 制約 |
|-----------------|----------|---------------|------|
| 16 | 1 (mono) | 2バイト | pcm_dataは2バイトの倍数 |
| 16 | 2 (stereo) | 4バイト | pcm_dataは4バイトの倍数 |
| 32 | 1 (mono) | 4バイト | pcm_dataは4バイトの倍数 |

アラインメント違反はエラーとする（既存の`validate_and_normalize_pcm_args()`に準拠）。

#### 7.6.2 チャンクサイズ

| 制約 | 値 | 理由 |
|------|-----|------|
| **最小チャンクサイズ** | なし（1サンプル以上） | `StreamingAudioBuffer`内で蓄積するため |
| **推奨チャンクサイズ** | 1〜3秒 | ネットワーク効率とリアルタイム性のバランス |
| **最大チャンクサイズ** | 30秒 | Whisperエンコーダの最大入力長 |

**重要**: チャンクサイズに厳密な最小制限はない。バッファに蓄積し`min_chunk_sec`（デフォルト1秒）に達するまで推論を実行しない。

#### 7.6.3 サンプルレートの一貫性

1つのストリーミングセッション内で`sample_rate`を途中変更することは**禁止**。初回チャンクのsample_rateでリサンプラーが初期化され、以降は同じレートを前提とする。異なるsample_rateのチャンクが来た場合はエラーを返す。

#### 7.6.4 リサンプリングの連続性

入力が16kHz以外の場合、リサンプリングが必要になる。現在の`MyResampler`（`resample.rs:75`）は`resample()`呼び出しごとに`self.resampler.reset()`するため、チャンク境界でSincフィルタの状態が失われ、不連続アーティファクトが発生する。

**対策**: `StreamingAudioBuffer`内のリサンプラーは**セッション全体で1インスタンスを保持**し、`reset()`を呼ばない。rubatoの`process_into_buffer()`をチャンクごとに呼ぶ方式にする:

```rust
impl StreamingAudioBuffer {
    pub fn append_pcm(&mut self, pcm: &[f32], sample_rate: u32) -> Result<()> {
        if sample_rate as usize == SAMPLE_RATE {
            self.pcm_buffer.extend(pcm.iter());
        } else {
            let resampler = self.resampler.get_or_insert_with(||
                StreamingResampler::new(sample_rate as usize, SAMPLE_RATE)
            );
            let resampled = resampler.process_chunk(pcm)?;
            self.pcm_buffer.extend(resampled.iter());
        }
        Ok(())
    }
}
```

`StreamingResampler`は`MyResampler`を拡張し、`reset()`を呼ばずにチャンクを逐次処理する。rubatoの`SincFixedIn`はチャンク間で内部状態を保持するため、`process_into_buffer()`を繰り返し呼ぶだけで連続性が維持される。

rubatoの`SincFixedIn`は`input_frames_next()`で要求するフレーム数が変動するため（初期化時のchunk_size=1024に基づく）、入力が`input_frames_next()`未満の場合は内部バッファに蓄積し、次の呼び出しで処理する:

```rust
/// pending バッファの最大サイズ（サンプル数）。
/// 48kHz入力で30秒分 = 1,440,000サンプル。これを超える蓄積はエラーとする。
const MAX_PENDING_SAMPLES: usize = 48000 * 30;

pub struct StreamingResampler {
    resampler: SincFixedIn<f32>,
    output_buffer: Vec<Vec<f32>>,
    pending: Vec<f32>,
}

impl StreamingResampler {
    pub fn process_chunk(&mut self, pcm: &[f32]) -> Result<Vec<f32>> {
        self.pending.extend_from_slice(pcm);
        if self.pending.len() > MAX_PENDING_SAMPLES {
            return Err(anyhow!("resampler pending buffer overflow: {} samples exceeds limit {}",
                self.pending.len(), MAX_PENDING_SAMPLES));
        }
        let mut output = Vec::new();
        let mut input_frames_next = self.resampler.input_frames_next();
        while self.pending.len() >= input_frames_next {
            let chunk = &self.pending[..input_frames_next];
            let (nbr_in, nbr_out) = self.resampler
                .process_into_buffer(&[chunk], &mut self.output_buffer, None)?;
            output.extend_from_slice(&self.output_buffer[0][..nbr_out]);
            self.pending.drain(..nbr_in);
            input_frames_next = self.resampler.input_frames_next();
        }
        Ok(output)
    }
}
```

#### 7.6.5 Mel変換の効率

Mel変換は**バッファ全体に対して一括で行う**。`StreamingAudioBuffer.get_mel_tensor()`はバッファ内の全PCMをまとめて`log_mel_spectrogram_()`に渡す。バッファ全体が30秒パディングされてWhisperエンコーダに入力される。

**`log_mel_spectrogram_()`のパディング動作** (`whisper-lib/src/whisper/audio.rs:169-184`):
- `n_len = samples.len() / fft_step` でフレーム数を算出
- `pad = 100 * length / 2` でパディング量を決定（`length`=30秒の場合 pad=1500フレーム）
- n_lenをpadの倍数に切り上げ、さらにpad分を追加
- バッファが短い場合（例: 1秒 = 100フレーム）でも30秒にパディングされるため、Whisperエンコーダの入力形状は常に満たされる

### 7.7 jobworkerp-rsとの統合設定

ワーカー作成時の設定例:
```shell
jobworkerp-client worker create \
  --name "WhisperStreaming" \
  --runner-id <plugin_runner_id> \
  --settings '<WhisperSetting protobuf>' \
  --response-type DIRECT \
  --use-static \
  --channel gpu --concurrency 1
```

ジョブ投入とストリーミング利用:
```shell
# 1. ストリーミングジョブ開始（初回PCMチャンク付き）
#    → setup_feed_channel() → begin_stream() が呼ばれ、レスポンスストリームが返される
#    → レスポンスヘッダ x-job-id-bin から job_id を取得
jobworkerp-client job enqueue-for-stream \
  --worker "WhisperStreaming" \
  --using "run_streaming" \
  --args '<WhisperStreamingArg{pcm_data: 2sec chunk}>'

# 2. 後続PCMチャンクを投入（FeedToStream RPC）
#    データは mpsc チャネル経由でプラグインに届く
jobworkerp-client job feed-to-stream \
  --job-id <job_id> \
  --data '<WhisperStreamingArg{pcm_data: 2sec chunk}>'

# 3. 最終チャンク（is_final=true → Sender drop → channel closed）
jobworkerp-client job feed-to-stream \
  --job-id <job_id> \
  --data '<WhisperStreamingArg{pcm_data: last chunk}>' \
  --is-final
# → receive_stream() が Disconnected を検知 → finish() → Ok(None) でストリーム終了

# 非ストリーミングモード（全PCMを一括処理）
jobworkerp-client job enqueue \
  --worker "WhisperStreaming" \
  --using "run_streaming" \
  --args '<WhisperStreamingArg{pcm_data: full audio}>' \
  --streaming-type None
```

### 7.8 collect_stream の実装

`StreamingType::Internal`（ワークフロー内でのストリーミング利用）に対応するため、`collect_stream()`をオーバーライドする:

```rust
fn collect_stream(
    &self,
    stream: BoxStream<'static, ResultOutputItem>,
    _using: Option<&str>,
) -> CollectStreamFuture {
    Box::pin(async move {
        let mut all_segments = Vec::new();
        let mut last_offset = 0.0;
        let mut stream = stream;

        while let Some(item) = stream.next().await {
            match item.item {
                Some(result_output_item::Item::Data(data)) => {
                    match WhisperStreamingResult::decode(data.as_slice()) {
                        Ok(result) => {
                            all_segments.extend(result.new_confirmed_segments);
                            last_offset = result.current_offset;
                        }
                        Err(e) => {
                            tracing::warn!("Failed to decode streaming result in collect_stream: {}", e);
                            // Skip malformed chunks rather than failing the entire collection
                        }
                    }
                }
                Some(result_output_item::Item::End(trailer)) => {
                    return Ok((
                        WhisperStreamingResult {
                            new_confirmed_segments: all_segments,
                            tentative_text: String::new(),
                            current_offset: last_offset,
                            is_final: true,
                        }.encode_to_vec(),
                        trailer.metadata,
                    ));
                }
                _ => {}
            }
        }
        Ok((WhisperStreamingResult {
            new_confirmed_segments: all_segments,
            tentative_text: String::new(),
            current_offset: last_offset,
            is_final: true,
        }.encode_to_vec(), HashMap::new()))
    })
}
```

### 7.9 タイムアウトとキャンセル

- セッションタイムアウトの管理はjobworkerp-rs側の責務
- プラグイン側は`cancel()`が呼ばれた際にストリーミング状態をリセットする:
  ```rust
  fn cancel(&mut self) -> bool {
      // feed_rx を take() + drop() することで channel を閉じる。
      // これにより receive_stream() 内の rx.recv().await が None を返し、
      // ブロッキング待機が解除される。
      if let Some(rx) = self.feed_rx.take() {
          drop(rx);
      }
      self.streaming_processor = None;
      self.stream_finished = false;
      true
  }
  ```
- `receive_stream()`がfeedチャネルの`recv().await: None`を検知し`finish()`完了後、`stream_finished`フラグを設定。次の`receive_stream()`で`Ok(None)`を返してストリーム終了。状態はリセットされ次のセッションに備える
- 異常系: 前のセッションが残っている状態で新しい`setup_feed_channel()`/`begin_stream()`が呼ばれた場合は、前のセッションを破棄して新セッションを開始（警告ログ出力）

**cancel()とreceive_stream()の競合安全性:**

`cancel(&mut self)` と `receive_stream(&mut self)` は両方 `&mut self` を要求する。Rustの借用規則により同時呼び出しは構造的に不可能であり、追加の同期機構（`tokio::select!`、`AtomicBool`等）は不要。

jobworkerp-rsは `concurrency=1` の同一tokioタスク内でこれらを順次呼び出す。外部からのキャンセルは以下の間接的な経路で実現される:

1. jobworkerp-rs側がfeedチャネルの`Sender`をdropする
2. `receive_stream()` 内の `rx.recv().await` が `None` を返す
3. `finish()` → 最終結果返却 → `stream_finished = true`
4. 次の `receive_stream()` で `Ok(None)` を返しストリーム終了

feedデータが高速に到着する場合も、`recv().await` はチャネルにデータがあれば即座に返るが、`process_chunk()` が `None`（`min_chunk_sec` 未到達）を返す場合はループの先頭に戻り再び `recv().await` で次のfeedを待機する。CPUビジーループは発生しない。

### 7.10 FeedToStream の利用仕様

本プラグインでは、jobworkerp-rsが提供する `FeedToStream` RPC（参照: `STREAMING.md`, `PLUGIN_DEVELOPMENT.md`）を利用してPCMチャンクのストリーミング投入を実現する。

#### 7.10.1 前提条件

| 条件 | 設定 | 理由 |
|------|------|------|
| `use_static` | `true` | プラグインインスタンスがプーリングされfeedチャネルが永続する |
| channel concurrency | `1` | feed対象のrunnerインスタンスが一意に特定される |
| `need_feed` | `true` | `MethodSchema`で宣言。`FeedToStream` RPCの受け入れを有効化 |
| `streaming_type` | `Response` or `Internal` | ストリーミングモードでの実行が必須 |

#### 7.10.2 gRPC プロトコル（jobworkerp-rs提供）

```protobuf
// JobService に既存
rpc FeedToStream(FeedToStreamRequest) returns (FeedToStreamResponse);

message FeedToStreamRequest {
  jobworkerp.data.JobId job_id = 1;  // EnqueueForStreamのレスポンスヘッダから取得
  bytes data = 2;                     // WhisperStreamingArgのprotobufバイナリ
  bool is_final = 3;                  // trueでSenderをdrop（feed終了シグナル）
}

message FeedToStreamResponse {
  bool accepted = 1;
}
```

#### 7.10.3 データ転送経路

- **Standalone mode**: `mpsc` チャネルを直接使用（`ChanFeedSenderStore`に保持）
- **Scalable mode (Redis)**: Redis Pub/Sub (`job_feed:{job_id}`) 経由。ワーカー側のブリッジタスクが購読し `mpsc` チャネルに転送

いずれの場合もプラグインは `mpsc::Receiver` から `recv().await` で取り出す。転送経路の違いはプラグイン側からは透過的。

#### 7.10.4 feedデータの形式

feedデータは `Vec<u8>` としてチャネルに届く。本プラグインでは `WhisperStreamingArg` のprotobufバイナリとして解釈する:

```protobuf
// streaming_arg.proto（begin_stream引数とfeedデータで共通）
message WhisperStreamingArg {
  bytes pcm_data = 1;
  optional uint32 sample_rate = 2;
  optional uint32 channels = 3;
  optional uint32 bits_per_sample = 4;
  Language lang = 5;
  // reserved 6: is_finalはFeedToStreamRequest.is_finalで制御されるため
  // WhisperStreamingArgには含めない（セクション7.10.2参照）
  reserved 6;
}
```

**注意**: `is_final` フラグはプラグインに直接渡されない。jobworkerp-rsのブリッジ層が `is_final=true` を受けると `Sender` をdropし、プラグインは `recv().await` が `None` を返すことで終了を検知する。

#### 7.10.5 エラーケース（jobworkerp-rs側）

| 条件 | gRPCステータス |
|------|---------------|
| job_id が存在しない | `NOT_FOUND` |
| ジョブが RUNNING でない | `FAILED_PRECONDITION` |
| ジョブが非ストリーミング | `FAILED_PRECONDITION` |
| メソッドに `need_feed=true` がない | `FAILED_PRECONDITION` |
| feedチャネルが利用不可（ジョブ完了済み等） | `INTERNAL` |

## 8. VAD統合（オプション機能）

### 8.1 第1フェーズ: 簡易VAD

Whisper推論結果の`no_speech_prob`を簡易VADとして利用する。

**注意**: `no_speech_prob`はバッチ処理（30秒チャンク）前提の値であり、1-2秒の短いバッファでは信頼性が低下する。以下の対策を行う:

- バッファが5秒未満の場合は`no_speech_prob`判定をスキップ
- 5秒以上の連続無音（`no_speech_prob > 0.6` かつ `avg_logprob < -1.0`）でバッファをリセット

**`no_speech_prob > 0.6`閾値の使い分けに関する注意**: 既存バッチ処理の`decode_with_fallback()`（`whisper.rs`）では同じ閾値`NO_SPEECH_THRESHOLD = 0.6`を「Temperature Fallback不要」の判定に使用している。ストリーミングの簡易VADではこれを「無音区間のバッファリセット判定」に転用するが、用途が異なる点に留意すること。将来Silero VADに移行した際はこの判定は廃止される。

### 8.2 将来: Silero VAD統合

Silero VADのONNXモデルをCandle/ORTで実行。512サンプル単位での音声/無音判定により:
- 無音区間のスキップ
- 発話境界でのバッファリセット
- 処理効率の向上

## 9. パフォーマンス要件

### 9.1 レイテンシー目標

| 指標 | 目標値 | 備考 |
|------|--------|------|
| チャンク処理遅延 | < 500ms | 1秒チャンクの処理時間 |
| 確定テキスト遅延 | < 2秒 | 発話からテキスト確定まで |
| 暫定テキスト遅延 | < 1秒 | 発話からテキスト表示まで |

### 9.2 計算コストの考慮

**Encoder Forward再実行コスト**: `process_chunk()`ごとにバッファ全体（最大30秒）のEncoder Forwardを再実行する。

| モデル | Encoder Forward (GPU) | 推奨min_chunk_sec |
|--------|----------------------|-------------------|
| tiny | ~20ms | 0.5秒 |
| base | ~30ms | 0.5秒 |
| small | ~50ms | 1.0秒 |
| medium | ~100ms | 1.0秒 |
| large-v3 | ~200ms | 2.0秒 |

**RTF（Real-Time Factor）に関する注意**: Encoder Forwardはバッファ全体に対して実行されるため、バッファが長くなるほどコストが増大する。例: large-v3でバッファ30秒、`min_chunk_sec=0.5`の場合、0.5秒ごとにEncoder Forward (~200ms) + Decoder Forward を実行し、RTF > 0.4 となる。`min_chunk_sec`はモデルサイズに応じて上記の推奨値以上に設定すること。

**将来の最適化パス**: Encoder出力のインクリメンタルキャッシュ（前回のEncoder出力を保持し、新規音声部分のみ再計算）。ただしWhisperのConv2d stride=2があるため、境界部分の再計算が必要で実装が複雑。

### 9.3 リソース使用量

| リソース | 制約 |
|----------|------|
| GPU メモリ | 既存バッチ処理と同等（モデルは共有） |
| CPU メモリ | +30秒分のPCMバッファ（VecDeque, 約1.9MB） |
| GPU 利用率 | チャンク処理時のみ（連続占有しない） |

### 9.4 スループット

- 最大同時ストリーム数はGPUメモリとモデルサイズに依存
- Largeモデル（24GB GPU）: 1ストリーム推奨
- Smallモデル（8GB GPU）: 2-3ストリーム可能

## 10. 処理シーケンス

### 10.1 正常系（AlignAtt、シングルトンモード）

セクション7.5のシーケンス図を参照。ここではAlignAttポリシーの内部動作に焦点を当てる:

```
FeedToStream(chunk) /     StreamingProcessor           AlignAttPolicy
begin_stream(chunk)              │                          │
       │── append PCM ──────────→│                          │
       │                         │                          │
 receive_stream()                │                          │
       │── process_chunk() ─────→│                          │
       │                         │── check min_chunk_sec    │
       │                         │   (1sec reached)         │
       │                         │── mel変換                │
       │                         │── encoder forward        │
       │                         │── decoder forward ──────→│
       │                         │   + cross-attn weights   │── should_stop()
       │                         │                          │   argmax(attn) vs
       │                         │                          │   content_frames
       │                         │                          │   (停止判定)
       │                         │── commit_tokens() ──────→│
       │                         │←── confirmed tokens ─────│
       │←── return result ──────│                          │
       │   (confirmed: "こんにちは"                          │
       │    tentative: "世界")                               │
```

### 10.2 バッファトリミング

```
バッファが buffer_trimming_sec (15秒) を超過した場合:

1. 確定済みテキストの最後のトークンの終了時刻を取得
2. audio_buffer.trim_before(時刻) で音声を削除（VecDeque front除去）
3. buffer_time_offsetを更新
4. hypothesis_buffer.pop_committed(時刻) で対応する確定トークンも削除
```

**注意**: トリミング後にバッファが `min_chunk_sec` 未満になるのは正常な動作である。次の `process_chunk()` 呼び出しでは冒頭の `audio_buffer.duration() < config.min_chunk_sec` チェックにより `None` が返却され、新たなfeedデータの到着まで推論は実行されない。

### 10.3 ポリシーフォールバック

```
StreamingProcessor::new():
  1. policy == ALIGN_ATT かつ model が非量子化 → AlignAttPolicy
  2. policy == ALIGN_ATT かつ model が量子化 → 警告ログ、LocalAgreementPolicyへフォールバック
  3. policy == LOCAL_AGREEMENT → LocalAgreementPolicy
```

## 11. エラーハンドリング

| エラー種別 | 対応 |
|-----------|------|
| 無効なPCMデータ | `InvalidArgument`エラーを返却 |
| モデル推論失敗 | 当該チャンクをスキップ、次チャンクで再試行 |
| メモリ不足 | バッファを強制トリミングし、警告ログ出力 |
| AlignAtt非対応モデル | LocalAgreementに自動フォールバック、警告ログ |
| 確定が15秒以上出ない | バッファ強制リセット、警告ログ（freezeの防止） |

## 12. テスト計画

### 12.1 ユニットテスト

- `HypothesisBuffer`: 確定/暫定の分離ロジック
  - 完全一致ケース、部分一致ケース、不一致ケース
  - n-gram重複排除
  - `flush_with_confidence`（高確率即確定）
  - `flush_all`（ストリーム終了時の全確定）
- `AlignAttPolicy::should_stop`: 停止判定ロジック
  - attention位置が末尾近くで停止
  - attention位置が中間で続行
  - メディアンフィルタの効果
- `StreamingAudioBuffer`: バッファ蓄積・トリミング
  - リサンプリング精度
  - VecDeque trim_before の正確性
  - Melテンソル生成の正確性（バッチ処理と比較）
  - content_frames計算の正確性
- `StreamingToken`確率取得: `StreamingProcessor::decode_streaming()`のトークン確率
- `StreamingResampler`: チャンク境界での連続性
  - 一括処理（全データを1回のprocess_chunk）と分割処理（小チャンクで複数回process_chunk）の結果比較（サンプル値の誤差が閾値以内）
  - 異なるサンプルレート（44.1kHz, 48kHz → 16kHz）での正確性
  - pendingバッファの蓄積と排出（input_frames_next未満のチャンク入力時）
  - 正弦波テスト（既知の周波数の正弦波を入力し、リサンプル後も同一周波数が保持されることを確認）

### 12.2 結合テスト

- **バッチ処理との精度比較**: 同一音声ファイルに対してバッチ処理とストリーミング処理のテキスト一致度を検証
- **日本語テスト**: 日本語音声ファイルでの動作確認（hallucinationチェック、文字化けチェック）
- **長時間音声テスト**: 10分以上の音声でバッファトリミングが正しく動作するか、メモリリークがないか
- **ポリシー切り替えテスト**: AlignAtt → LocalAgreement フォールバックの動作確認（量子化モデルでの自動フォールバック含む）
- **レイテンシー計測**: チャンクごとの処理時間とテキスト確定遅延
- **E2Eストリーミングフロー**: `setup_feed_channel()` → `begin_stream()` → `receive_stream()` ループの完全な動作確認（mpscチャネル経由のfeedデータ投入をモック）
- **cancel()テスト**: ストリーミング中の`cancel()`呼び出し後のリソース解放（`feed_rx` drop、`streaming_processor` 解放）を確認
- **collect_stream()テスト**: `StreamingType::Internal`でのストリーミング結果集約（セグメント結合の正確性）
- **空バッファfinish()テスト**: 全音声が確定済みの状態で`finish()`を呼んだ場合の正常動作（空StreamingOutput返却）
- **AlignAtt停止判定テスト**: attention位置が音声末尾付近の場合に停止する/中間の場合に続行するケースの確認
- **ストリーミングリサンプラー結合テスト**: 実音声ファイル（48kHz）を小チャンクに分割して `StreamingAudioBuffer.append_pcm()` に逐次投入し、一括処理との16kHzリサンプル結果を比較

### 12.3 テスト実行

```bash
# ストリーミング関連テスト
cargo test --release --features cuda,cudnn streaming -- --test-threads=1

# 全テスト（既存テストの回帰確認含む）
cargo test --release --features cuda,cudnn -- --test-threads=1
```

## 13. 実装フェーズ

### フェーズ1: Candle修正とコアコンポーネント

Candle修正とwhisper-lib内の個別コンポーネントを実装・テストする。各コンポーネントは独立してユニットテスト可能。

1. Candle `MultiHeadAttention`にAttention Weights返却メソッド追加
2. `ResidualAttentionBlock`, `TextDecoder`, `WhisperWrapper`の対応メソッド追加
3. Alignment heads テーブルの移植（whisper-lib）
4. `HypothesisBuffer` の実装とテスト（whisper-lib、Whisper非依存の純粋アルゴリズム）
5. `StreamingAudioBuffer` の実装とテスト（whisper-lib、Mel変換の正確性を既存バッチ処理と比較検証）
6. `StreamingPolicy` trait と `AlignAttPolicy` の実装（whisper-lib）
7. `LocalAgreementPolicy` の実装（whisper-lib）
8. suppress_tokens計算・特殊トークンID解決のヘルパー関数をwhisper-libに切り出し

### フェーズ2: 統合と結合テスト

`StreamingProcessor`の実装とプラグイン統合。フェーズ1の全コンポーネントが完成していることが前提。

**前提条件**: jobworkerp-rsの `FeedToStream` RPC およびプラグインAPI（`setup_feed_channel()`, `supports_feed()`, `feed_data_proto()`, `MethodSchema.need_feed`）がjobworkerp-rs本体（サーバー側）およびjobworkerp-clientモジュール（プロト定義・traitインターフェース）の両方で実装済みであること。現在の`modules/jobworkerp-client` submoduleにはこれらのインターフェースが含まれている。

1. `StreamingProcessor` の実装（whisper-lib、内部にgreedy decodeロジックを持つ）
2. Protobuf定義の追加（`streaming_arg.proto`, `streaming_result.proto`, `WhisperSetting`拡張）
3. `whisper-runner`でのプラグインストリーミング実装:
   - `setup_feed_channel()` / `supports_feed()`: FeedToStreamチャネル設定
   - `begin_stream()`: 初回PCMチャンクでProcessor初期化
   - `receive_stream()`: feedチャネルからPCM取り出し + 推論結果の返却
   - 非ストリーミング`run()`対応（セクション7.4.6）
   - `method_proto_map()`に`run_streaming`メソッド追加（`output_type: Both`, `need_feed: true`）
4. `collect_stream()`のオーバーライド実装（`StreamingType::Internal`対応）
5. 結合テスト（バッチ処理との精度比較、日本語テスト）
6. CLIテストツール対応

### フェーズ3: 最適化（将来）

1. VAD統合（Silero VAD ONNX）
2. Encoderインクリメンタルキャッシュ
3. 複数ストリームの並行処理（`concurrency > 1`対応）

## 14. 制約と前提

- Whisperモデルの重み変更・ファインチューニングは行わない
- Candle fork（`modules/candle`）を修正する。上流への影響なし
- jobworkerp-rsの`begin_stream()`/`receive_stream()`プラグインAPIと`FeedToStream` RPC（channelベース）を使用してストリーミング出力を実現する。ジョブ投入時に`StreamingType::Response`を指定しストリーミングモードを起動、`FeedToStream` RPCで後続PCMチャンクを投入する
- `output_type: Both`、`need_feed: true`により、同一メソッド`run_streaming`で非ストリーミング（`run()`）とストリーミング（`setup_feed_channel()`/`begin_stream()`/`receive_stream()` + `FeedToStream`）の両方に対応
- ワーカーは`use_static=true`、`concurrency=1`で構成する前提。プラグインインスタンスがプーリングされ、GPUリソースの排他制御が保証される
- 音声入力は16kHz/monoへのリサンプリングを前提
- GPUメモリに余裕がある前提（ストリーム処理中はモデルをGPU上に保持）
- 量子化モデル（`QWhisper`）はAttention Weights非対応のため、LocalAgreementにフォールバック

## 15. 参考資料

### 15.1 論文

| 論文 | URL | 関連箇所 |
|------|-----|----------|
| Simul-Whisper: Attention-Guided Streaming Whisper with Truncation Detection (INTERSPEECH 2024) | https://arxiv.org/abs/2406.10052 | Attention-Guided Decoding、IF切断検出。AlignAtt方式の基盤。停止閾値l=12フレームの根拠 |
| Simultaneous Translation with Offline Speech and LLM Models (IWSLT 2025) | https://arxiv.org/abs/2506.17077 | AlignAttポリシー、4バッファ管理、VADとの統合手法、ASRレイテンシー指標 |

### 15.2 参考実装

| リポジトリ | ローカルパス | 参照した主要ファイル |
|-----------|-------------|-------------------|
| WhisperLiveKit | `external/WhisperLiveKit/` | 下記参照 |
| Simul-Whisper | https://github.com/backspacetg/simul_whisper | Attention-Guided Decodingの参考実装 |
| SimulStreaming | https://github.com/ufal/SimulStreaming | AlignAttポリシーの参考実装 |

**WhisperLiveKit 参照ファイル:**

| ファイル | パス | 参照内容 |
|---------|------|----------|
| AlignAtt（主要） | `external/WhisperLiveKit/whisperlivekit/simul_whisper/simul_whisper.py` | AlignAttデコーダ実装。`_process_cross_attention()` (L336-379): alignment headsの抽出・正規化・メディアンフィルタ・平均化。`_get_attended_frames()` (L381-383): 停止判定のargmax。`_init_state()` (L91-107): alignment heads → align_source マッピング構築 |
| Alignment Heads定義 | `external/WhisperLiveKit/whisperlivekit/whisper/__init__.py` L41-56 | `_ALIGNMENT_HEADS`: モデル別のalignment heads定義（base85エンコード）。`set_alignment_heads()` (model.py L363-370): デコード |
| AudioProcessor | `external/WhisperLiveKit/whisperlivekit/audio_processor.py` | ストリーミングパイプライン全体制御、PCMバッファ管理 |
| HypothesisBuffer | `external/WhisperLiveKit/whisperlivekit/local_agreement/online_asr.py` | LocalAgreement Policyの核心実装。`flush()` (L59-86): LCPマッチング。`chunk_completed_sentence()`/`chunk_completed_segment()` (L270-340): バッファトリミング |
| BENCHMARK.md | `external/WhisperLiveKit/BENCHMARK.md` | LocalAgreement vs SimulStreaming の性能比較データ。WER、RTF、タイムスタンプMAE |
| FixedVADIterator | `external/WhisperLiveKit/whisperlivekit/silero_vad_iterator.py` | Silero VAD統合。512サンプル単位処理 |
| カスタムモデルガイド | `external/WhisperLiveKit/docs/default_and_custom_models.md` L77 | alignment heads不明時のフォールバック戦略（デコーダ最終半分の層の全ヘッド） |

### 15.3 本プロジェクト内の関連ファイル

| ファイル | パス | 関連内容 |
|---------|------|----------|
| MultiHeadAttention | `modules/candle/candle-transformers/src/models/whisper/model.rs` L26-136 | **修正対象**: `qkv_attention()` (L100-131) でAttention Weights `w` を計算・破棄。`forward_with_attn_weights()` 追加先 |
| ResidualAttentionBlock | `modules/candle/candle-transformers/src/models/whisper/model.rs` L140-207 | **修正対象**: `forward()` (L177-199) にcross_attn weights伝搬パスを追加 |
| TextDecoder | `modules/candle/candle-transformers/src/models/whisper/model.rs` L305-372 | **修正対象**: `forward()` (L345-355) に指定層のcross-attn weights収集機能を追加 |
| Whisper Config | `modules/candle/candle-transformers/src/models/whisper/mod.rs` L22-35 | Config構造体。alignment_headsフィールドの追加が必要 |
| WhisperWrapper | `modules/candle-wrapper/src/whisper.rs` | `decoder_forward_with_cross_attn()`メソッド追加先。QWhisperのフォールバック処理 |
| Decoder | `whisper-runner/src/whisper.rs` L50-360 | 現在のデコードループ。`decode()` (L158-240): トークン生成。ストリーミング用greedy decodeは`StreamingProcessor`内に別途実装（セクション5.8参照） |
| WhisperRunModel | `whisper-runner/src/runner.rs` | メイン制御。`decode_with_provider()` (L136-160) |
| PluginRunner FFI | `whisper-runner/src/lib.rs` | プラグインエントリポイント。`setup_feed_channel()`/`begin_stream()`/`receive_stream()`実装先、`method_proto_map()`に`run_streaming`追加 |
| MelTensorProvider | `whisper-runner/src/audio/trans.rs` | 音声→Melテンソル変換 trait。StreamingAudioBufferの参考 |
| PcmTensorProcessor | `whisper-runner/src/audio/trans.rs` | メモリ内PCM処理。StreamingAudioBufferの参考 |
| PCMユーティリティ | `whisper-runner/src/audio/pcm.rs` | `bytes_to_f32_samples()`, `validate_and_normalize_pcm_args()`。ストリーミング入力のバリデーションで再利用 |
| WhisperLoaderImpl | `whisper-lib/src/whisper/model.rs` | モデルロード処理。ストリーミングでも同じローダーを使用 |
| Segment / DecodingResult | `whisper-lib/src/whisper/segment.rs` | 既存のセグメント構造体。StreamingSegmentとは別定義（ストリーミングではDecodingResultの全フィールドは不要） |
| log_mel_spectrogram_ | `whisper-lib/src/whisper/audio.rs` | Melスペクトログラム計算。StreamingAudioBufferで利用 |
| Protobuf定義 | `whisper-protobuf/protobuf/whisper/` | `whisper_setting.proto`, `pcm_arg.proto`, `whisper_result.proto` |
| MultiMethodPluginRunner trait | `modules/jobworkerp-client/src/plugins.rs` | `begin_stream()`, `receive_stream()`, `collect_stream()`, `setup_feed_channel()`, `supports_feed()` のtrait定義 |

### 15.4 jobworkerp-rs ドキュメント

| ドキュメント | パス | 参照内容 |
|-------------|------|----------|
| PLUGIN_DEVELOPMENT.md | `jobworkerp-rs-ws/github/PLUGIN_DEVELOPMENT.md` | プラグイン開発ガイド。`begin_stream()`/`receive_stream()`パターン、`output_type`、`method_proto_map()`定義方法。**FeedToStream**: `setup_feed_channel()`/`supports_feed()`/`need_feed`/`feed_data_proto`の実装パターン |
| STREAMING.md | `jobworkerp-rs-ws/github/STREAMING.md` | ストリーミング機能詳細。`StreamingType`、`ResultOutputItem`、`collect_stream()`、`use_static`連携。**FeedToStream RPC**: プロトコル定義、前提条件、データ転送経路（Standalone/Scalable）、エラーケース |
| README.md | `jobworkerp-rs-ws/github/README.md` | jobworkerp-rs全体アーキテクチャ。ワーカー定義（`use_static`, `broadcast_results`, `concurrency`）、チャンネル構成 |

## 16. 未解決課題（解決済み）

以下の課題はすべて設計判断を行い、仕様書の該当セクションに反映済みである。

### 16.1 Tokenizer/suppress_tokens の共有設計 — **解決済み**

**判断**: Clone方式を採用。`Arc`共有は行わない。

`tokenizers::Tokenizer`と`Tensor`のcloneはいずれも内部のArcベース参照カウント増加のみで低コスト。`StreamingProcessor`（`whisper-lib`）と`Decoder`（`whisper-runner`）は別クレートのためArc共有は依存方向の問題を招く。

→ セクション5.6「注1: Tokenizer/suppress_tokensのClone方式について」に反映

### 16.2 supports_feed(None) の挙動 — **解決済み**

**判断**: `None` では `false` を返す。

本プラグインは3メソッドを持ち、jobworkerp-rsは必ず `using` を指定して呼び出す。`None` で `true` を返すとfeed非対応メソッドで誤動作リスクがある。

→ セクション7.4.3のコード修正に反映

### 16.3 receive_stream() のブロッキングモデルとcancel競合 — **解決済み**

**判断**: 追加対策不要。`&mut self` の排他性により同時呼び出しは構造的に不可能。

`cancel(&mut self)` と `receive_stream(&mut self)` は両方 `&mut self` を要求。Rustの借用規則で同時呼び出し不可。外部キャンセルはfeedチャネルのSender drop → `recv().await` が `None` 返却で自然終了する。`tokio::select!` / `AtomicBool` は不要。

→ セクション7.9「cancel()とreceive_stream()の競合安全性」に反映

### 16.4 WhisperSetting proto再生成の影響範囲 — **解決済み**

**判断**: 後方互換性あり。既存コード変更不要。

proto3のフィールド追加は後方互換。フィールド10に`StreamingConfig`追加で既存フィールド1-5と衝突なし。`cargo build`で`prost_build`が自動再生成。

→ セクション6.3末尾「proto再生成の手順と影響範囲」に反映

### 16.5 Language enum の共通化 — **解決済み**

**判断**: トップレベル `language.proto` に切り出し、3つのprotoからimport。

nested enum（message内）からトップレベルenumへの移動でもバイナリ互換。Rust側の型名が `whisper_arg::Language` → `Language` に変更される。

→ セクション6.0「Language enum の共通化」に反映

### 16.6 StreamingConfig.policy の enum化 — **解決済み**

**判断**: `string` → proto3 enum に変更。`StreamingPolicy`（`ALIGN_ATT = 0`, `LOCAL_AGREEMENT = 1`）と`BufferTrimmingMode`（`SEGMENT = 0`, `SENTENCE = 1`）を定義。

enum 0がデフォルトのため `ALIGN_ATT` と `SEGMENT` が自然なデフォルトとなり、アプリケーション層でのフォールバック処理が不要になる。

→ セクション6.3のStreamingConfig定義、デフォルト値表、セクション10.3の擬似コードに反映

### 16.7 StreamingOutput に is_final フラグ追加 — **解決済み**

**判断**: `WhisperStreamingResult` に `bool is_final = 4;` を追加。`StreamingOutput` にも `pub is_final: bool` を追加。

`finish()` 呼び出し後の結果で `is_final = true` を設定。クライアントはデータレベルで最終結果を区別可能になる。

→ セクション5.7（`StreamingOutput`）、セクション6.2（`WhisperStreamingResult`）、セクション7.4.5（`receive_stream()`内の設定）に反映

### 16.8 バッファトリミング後の min_chunk_sec 未満ケース — **解決済み**

**判断**: 追加実装不要。仕様として明確化のみ。

トリミング後にバッファが `min_chunk_sec` 未満になるのは正常動作。`process_chunk()` 冒頭のチェックで `None` 返却 → 次のfeed到着まで待機。

→ セクション10.2末尾の注記に反映

### 16.9 ストリーミングリサンプラーのチャンク境界テスト — **解決済み**

**判断**: テスト計画に追加。

ユニットテスト（一括vs分割比較、異サンプルレート、pendingバッファ、正弦波テスト）と結合テスト（実音声48kHz→16kHz分割投入）を追加。

→ セクション12.1（ユニットテスト）、セクション12.2（結合テスト）に反映

## 17. 既知の課題（未解決）

ストリーミング認識の出力品質に関する既知の課題。バッチ処理（非ストリーミング）では発生しない。

### 17.1 Confidence commitによるwarm-up期の断片重複

**状態**: 対策済み（デフォルト無効化 + warm-upガード）

**現象**: `confidence_threshold > 0.0` を設定した場合、ストリーミング開始直後（デコーダwarm-up期）にデコーダ出力が不安定で、高confidenceと判定された断片が次々にcommitされ、重複テキストが蓄積する。

**例**（`confidence_threshold=0.95`、1秒チャンク、`001-sibutomo.mp3`）:
```
無 + 添加のシャボン玉 + 加のシャボン + 添加のシャボ + ン + 無添加のシャボン玉石鹸ならもう安心...
```

序盤の5つの断片が独立にcommitされ、結合すると「無添加のシャボン玉加のシャボン添加のシャボン」と破壊的な重複が発生する。

**原因**: ストリーミング初期はバッファが短く（1-3秒）デコーダ出力のトークン化が安定しない。LCPマッチではこの不安定さを吸収できるが、confidence commitは高確率トークンを無条件にcommitするため断片が蓄積する。Python（WhisperLiveKit）では `confidence_validation` がデフォルト `False` のため発生しない。

**対策**:
1. `confidence_threshold` のデフォルトを `0.0`（無効）に変更（Python互換）
2. `flush_with_confidence()` にwarm-upガードを追加: `committed_in_buffer` が空（LCPで一度もcommitされていない）間はconfidence commitをスキップ

**影響ファイル**: `hypothesis_buffer.rs`（warm-upガード）、`processor.rs`（デフォルト値）

### 17.2 句読点（`!`）の消失 — LCPの構造的限界

**状態**: 未解決

**現象**: バッチ処理では `安心!天然の保湿成分` と認識される箇所が、ストリーミングでは `安心天然の保湿成分` となり `!` が消失する。

**テスト音源**: `001-sibutomo.mp3`（シャボン玉石鹸CM）

**メカニズム**:
1. ラウンドN: デコーダが `[..., 安心, !, 天然, ...]` を出力 → buffer = `[!, 天然, ...]`
2. ラウンドN+1: デコーダが `[..., 安心, 天然, ...]` を出力（`!` なし）
3. LCPマッチ: `buffer[0]="!"` vs `new[0]="天然"` → 不一致 → break
4. buffer更新: buffer = `[天然, ...]`（`!` が消失）

`!` はデコーダが一部のラウンドでしか出力しないため、LCPの「連続2ラウンドで一致」という確認条件を満たせない。

**confidence commitによる解決の限界**: `confidence_threshold` を有効化すれば `!`（高confidence）を即commitできるが、17.1のwarm-up期問題が再発する。warm-upガードがあっても、LCPで最初のcommitが発生した後はconfidence commitが有効になり、依然としてデコーダが不安定な時期に断片がcommitされるリスクがある。

**改善案**（優先度順）:
1. **プロンプトコンテキスト強化**: `build_prompt()` で確定済みテキストをデコーダプロンプトに含めることで、デコーダの句読点出力を安定化。現在も200文字の確定テキストをプロンプトに渡しているが、句読点の一貫性向上には不十分な可能性がある
2. **チャンクサイズ拡大**: `min_chunk_sec` を2-3秒に増やすことで、各ラウンドのコンテキストが長くなりデコーダ出力が安定する（レイテンシーとのトレードオフ）
3. **ポストプロセッシング**: 確定済みテキストに対して句読点補完ルールを適用（例: 「安心天然の」→「安心！天然の」）。ただしドメイン依存性が高い
4. **Beam search**: greedy decode（temperature=0）からbeam search に変更し、複数候補の中から句読点付きの解を優先する（計算コスト増大）

### 17.3 デコーダ出力の語彙揺れ（`玉石鹸` → `生石鹸`）

**状態**: 未解決

**現象**: バッチ処理では `シャボン玉石鹸` と正しく認識される語が、ストリーミングでは `シャボン生石鹸` に変化する。

**テスト音源**: `001-sibutomo.mp3`

**原因**: ストリーミングでは音声バッファが短い（数秒単位）ため、デコーダが持つコンテキストが不足し、音響的に類似する語（「玉」と「生」）の間で揺れる。バッファ成長の過程でラウンド4付近で「生石鹸」に切り替わり、LCPで「ン」（「シャボン」の末尾）だけがcommitされた後、次ラウンドで「生石鹸」が安定しcommitされる。

hypothesis bufferレベルでは対処不可能。デコーダ出力自体の改善が必要。

**改善案**:
1. **プロンプトコンテキスト管理の改善**: 固有名詞や商品名をプロンプトに含める仕組み（ユーザー辞書的機能）
2. **チャンクサイズ拡大**: より長いコンテキストでデコーダの安定性向上
3. **Beam search**: 複数候補から語彙的に整合性の高い解を選択
4. **言語モデルによる後処理**: 確定テキストに対してN-gramやLLMベースの修正を適用

### 17.4 バッファtrim後の末尾重複

**状態**: 対策済み（多層ガード）だが完全ではない

**現象**: バッファトリミング後、デコーダが確定済みテキストの末尾を再生成し、重複がcommitされることがある。

**例**: `0120-0055-95まで` の後に再度 `-0055-95まで` がcommitされる。

**現在の対策（3層ガード）**:
1. `strip_committed_overlap()`: N-gramサフィックス-プレフィックスマッチ + アンカーサーチ
2. `strip_post_trim_overlap()`: trim後5ラウンドの積極的な重複検出（containment check）
3. `text_containment_overlap()`: テキストレベルの部分文字列包含チェック

**残存ケース**: 数字・記号列（`-0055-95`）はアンカーサーチの偽陽性防止フィルタ（全桁数字/記号をスキップ）により検出されず、containment fallbackでも十分なオーバーラップ長に達しない場合がある。

**改善案**:
1. 数字列に特化したオーバーラップ検出の緩和（偽陽性リスクとのバランス）
2. バッファtrim時のコンテキストトークン数増加（`max_context_tokens` の拡大）
3. trim後のガードラウンド数の増加（現在5ラウンド）
