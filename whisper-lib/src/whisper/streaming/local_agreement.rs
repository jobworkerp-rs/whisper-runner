// LocalAgreement streaming policy: LCP-based token confirmation.
// Fallback policy when cross-attention weights are unavailable (e.g., quantized models).

use anyhow::Result;
use candle_core::Tensor;

use super::hypothesis_buffer::{HypothesisBuffer, StreamingToken};
use super::StreamingPolicy;

/// LocalAgreement policy: commits tokens based on LCP matching
/// with optional confidence-based early commit for high-confidence tokens.
pub struct LocalAgreementPolicy {
    confidence_threshold: Option<f32>,
}

impl LocalAgreementPolicy {
    pub fn new(confidence_threshold: f32) -> Self {
        let threshold = if confidence_threshold > 0.0 {
            Some(confidence_threshold)
        } else {
            None
        };
        Self {
            confidence_threshold: threshold,
        }
    }
}

impl StreamingPolicy for LocalAgreementPolicy {
    fn should_stop(
        &mut self,
        _attention_weights: &[(usize, Tensor)],
        _current_tokens: &[u32],
        _buffer_content_frames: usize,
    ) -> Result<bool> {
        // LocalAgreement does not use attention-based stopping
        Ok(false)
    }

    fn commit_tokens(
        &mut self,
        hypothesis_buffer: &mut HypothesisBuffer,
    ) -> Result<Vec<StreamingToken>> {
        Ok(hypothesis_buffer.flush_with_confidence(self.confidence_threshold))
    }

    fn name(&self) -> &str {
        "LocalAgreement"
    }
}
