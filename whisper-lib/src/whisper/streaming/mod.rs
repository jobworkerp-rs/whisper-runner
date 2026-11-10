// Streaming Whisper module: real-time speech recognition with AlignAtt/LocalAgreement policies.

pub mod align_att;
pub mod alignment_heads;
pub mod audio_buffer;
pub mod dtw;
pub mod hypothesis_buffer;
pub mod local_agreement;
pub mod processor;
pub mod segment_decoder;

use anyhow::Result;
use candle_core::Tensor;
use candle_transformers::models::whisper::Config;

use self::hypothesis_buffer::{HypothesisBuffer, StreamingToken};

/// Trait abstracting Whisper model operations needed for streaming.
/// Implemented by WhisperRunModel (in whisper-runner) to avoid circular dependencies.
pub trait WhisperModelForStreaming: Send + Sync {
    fn encoder_forward(&mut self, mel: &Tensor, flush: bool) -> candle_core::Result<Tensor>;
    fn decoder_forward(
        &mut self,
        x: &Tensor,
        xa: &Tensor,
        flush: bool,
    ) -> candle_core::Result<Tensor>;
    fn decoder_forward_with_cross_attn(
        &mut self,
        x: &Tensor,
        xa: &Tensor,
        flush: bool,
        alignment_layer_indices: &[usize],
    ) -> candle_core::Result<(Tensor, Vec<(usize, Tensor)>)>;
    fn decoder_final_linear(&self, x: &Tensor) -> candle_core::Result<Tensor>;
    fn reset_kv_cache(&mut self);
    fn config(&self) -> &Config;
}

/// A confirmed or tentative text segment from streaming recognition.
#[derive(Debug, Clone)]
pub struct StreamingSegment {
    pub start: f64,
    pub duration: f64,
    pub text: String,
}

/// Output from a single streaming chunk processing.
#[derive(Debug, Clone)]
pub struct StreamingOutput {
    /// Newly confirmed segments since last call
    pub new_confirmed_segments: Vec<StreamingSegment>,
    /// Tentative (uncommitted) text that may change
    pub tentative_text: String,
    /// Current buffer time offset
    pub current_offset: f64,
    /// Whether this is the final output (stream ended)
    pub is_final: bool,
}

/// Policy trait for deciding when to stop decoding and how to commit tokens.
pub trait StreamingPolicy: Send + Sync {
    /// Determine if decoding should stop at this token position.
    /// `attention_weights` contains cross-attention weights if available.
    /// `current_tokens` are the tokens decoded so far in this chunk.
    /// Returns Ok(true) if decoding should stop.
    fn should_stop(
        &mut self,
        attention_weights: &[(usize, Tensor)],
        current_tokens: &[u32],
        buffer_content_frames: usize,
    ) -> Result<bool>;

    /// Commit tokens from hypothesis buffer based on policy logic.
    /// Returns newly committed tokens.
    fn commit_tokens(
        &mut self,
        hypothesis_buffer: &mut HypothesisBuffer,
    ) -> Result<Vec<StreamingToken>>;

    /// Prepare for a new decode call (reset per-call state like rewind tracking).
    fn prepare_decode(&mut self) {}

    /// Reset policy state for a new streaming session.
    fn reset(&mut self) {}

    /// Get last computed token frames for timestamp extraction.
    fn last_token_frames(&self) -> Option<&[usize]> {
        None
    }

    /// Compute DTW-based per-token timestamps from cross-attention weights.
    /// Returns (start, end) pairs for each content token, or None if unavailable.
    fn compute_dtw_timestamps(
        &self,
        attention_weights: &[(usize, Tensor)],
        n_content_tokens: usize,
        prefix_len: usize,
        time_offset: f64,
        num_content_frames: usize,
    ) -> Result<Option<Vec<(f64, f64)>>> {
        let _ = (
            attention_weights,
            n_content_tokens,
            prefix_len,
            time_offset,
            num_content_frames,
        );
        Ok(None)
    }

    /// Policy name for logging.
    fn name(&self) -> &str;
}
