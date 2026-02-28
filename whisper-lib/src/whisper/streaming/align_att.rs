// AlignAtt streaming policy: attention-guided stop detection.
// Based on Simul-Whisper paper's alignment head analysis.

use anyhow::Result;
use candle_core::{IndexOp, Tensor};

use super::hypothesis_buffer::HypothesisBuffer;
use super::StreamingPolicy;

/// AlignAtt policy parameters.
pub struct AlignAttPolicy {
    /// Alignment head indices: (layer_idx, head_idx)
    alignment_heads: Vec<(usize, usize)>,
    /// Stop threshold in mel frames (~20ms per frame)
    stop_threshold_frames: usize,
    /// Median filter window size
    median_filter_width: usize,
    /// Previous most-attended frame for rewind detection
    last_attend_frame: i64,
    /// Rewind threshold in frames
    rewind_threshold: usize,
    /// Last computed token frames from should_stop (for timestamp extraction)
    last_token_frames: Option<Vec<usize>>,
}

impl AlignAttPolicy {
    pub fn new(
        alignment_heads: Vec<(usize, usize)>,
        stop_threshold_frames: usize,
        median_filter_width: usize,
    ) -> Self {
        Self {
            alignment_heads,
            stop_threshold_frames,
            median_filter_width,
            last_attend_frame: -1,
            rewind_threshold: 200,
            last_token_frames: None,
        }
    }

    /// Get the last computed token frames (for timestamp extraction).
    pub fn last_token_frames(&self) -> Option<&[usize]> {
        self.last_token_frames.as_deref()
    }

    /// Extract and process attention weights to compute per-token frame positions.
    /// Returns the attended-to frame for each token position, or None if unavailable.
    pub fn compute_token_frames(
        &self,
        attention_weights: &[(usize, Tensor)],
        current_tokens: &[u32],
    ) -> Result<Option<Vec<usize>>> {
        if attention_weights.is_empty() || current_tokens.is_empty() {
            return Ok(None);
        }

        let mut head_positions: Vec<Vec<f32>> = Vec::new();

        for (layer_idx, weights) in attention_weights {
            // weights shape: (batch, n_head, seq_len, source_len)
            let weights_data = weights.to_dtype(candle_core::DType::F32)?;
            let dims = weights_data.dims4()?;
            let n_heads = dims.1;
            let seq_len = dims.2;
            let _source_len = dims.3;

            for &(al, ah) in &self.alignment_heads {
                if al != *layer_idx {
                    continue;
                }
                if ah >= n_heads {
                    continue;
                }

                // Extract this head's attention: (seq_len, source_len)
                let head_attn = weights_data
                    .i((0, ah, .., ..))?
                    .to_vec2::<f32>()?;

                // For each token position, compute the argmax frame
                let mut positions = Vec::with_capacity(seq_len);
                for t in 0..seq_len {
                    let row = &head_attn[t];
                    // Z-score normalize
                    let mean: f32 = row.iter().sum::<f32>() / row.len() as f32;
                    let var: f32 =
                        row.iter().map(|x| (x - mean).powi(2)).sum::<f32>() / row.len() as f32;
                    let std = var.sqrt().max(1e-8);
                    let normalized: Vec<f32> = row.iter().map(|x| (x - mean) / std).collect();

                    // Median filter
                    let filtered = median_filter_1d(&normalized, self.median_filter_width);

                    // Argmax
                    let argmax = filtered
                        .iter()
                        .enumerate()
                        .max_by(|(_, a), (_, b)| a.total_cmp(b))
                        .map(|(i, _)| i as f32)
                        .unwrap_or(0.0);
                    positions.push(argmax);
                }

                head_positions.push(positions);
            }
        }

        if head_positions.is_empty() {
            return Ok(None);
        }

        // Compute average frame across heads for each token position
        let n_tokens = head_positions[0].len();
        let mut avg_frames = Vec::with_capacity(n_tokens);
        for t in 0..n_tokens {
            let positions: Vec<f32> = head_positions
                .iter()
                .filter_map(|p| p.get(t).copied())
                .collect();
            if positions.is_empty() {
                avg_frames.push(0);
            } else {
                let avg = positions.iter().sum::<f32>() / positions.len() as f32;
                avg_frames.push(avg as usize);
            }
        }
        Ok(Some(avg_frames))
    }

}

impl StreamingPolicy for AlignAttPolicy {
    fn should_stop(
        &mut self,
        attention_weights: &[(usize, Tensor)],
        current_tokens: &[u32],
        buffer_content_frames: usize,
    ) -> Result<bool> {
        // Compute and store all token frames for timestamp extraction
        let token_frames = self.compute_token_frames(attention_weights, current_tokens)?;
        self.last_token_frames = token_frames.clone();
        let stop_frame = token_frames.and_then(|f| f.last().copied());
        match stop_frame {
            Some(frame) => {
                // Rewind detection: within a single decode loop, attention should
                // move forward. A large backward jump indicates hallucination.
                if self.last_attend_frame >= 0 {
                    let last = self.last_attend_frame as usize;
                    if last > frame + self.rewind_threshold {
                        tracing::debug!(
                            "AlignAtt rewind: last={}, current={}, threshold={}",
                            last, frame, self.rewind_threshold,
                        );
                        // Reset so next call starts fresh
                        self.last_attend_frame = -1;
                        return Ok(true);
                    }
                }
                self.last_attend_frame = frame as i64;

                let remaining = buffer_content_frames.saturating_sub(frame);
                let should_stop = remaining <= self.stop_threshold_frames;
                if should_stop {
                    tracing::debug!(
                        "AlignAtt stop: frame={}, content_frames={}, remaining={}, threshold={}",
                        frame, buffer_content_frames, remaining, self.stop_threshold_frames,
                    );
                }
                Ok(should_stop)
            }
            None => Ok(false),
        }
    }

    fn commit_tokens(&mut self, hypothesis_buffer: &mut HypothesisBuffer) -> Result<()> {
        // AlignAtt uses LCP-based flush (same as LocalAgreement)
        // rather than flush_all, to avoid committing everything prematurely
        hypothesis_buffer.flush();
        Ok(())
    }

    fn prepare_decode(&mut self) {
        // Reset per-decode-call state so rewind detection only works
        // within a single decode loop, not across decode calls
        self.last_attend_frame = -1;
    }

    fn reset(&mut self) {
        self.last_attend_frame = -1;
        self.last_token_frames = None;
    }

    fn last_token_frames(&self) -> Option<&[usize]> {
        self.last_token_frames.as_deref()
    }

    fn name(&self) -> &str {
        "AlignAtt"
    }
}

/// 1D median filter for a sequence of values.
fn median_filter_1d(data: &[f32], window_size: usize) -> Vec<f32> {
    if data.is_empty() || window_size <= 1 {
        return data.to_vec();
    }

    let half = window_size / 2;
    let mut result = Vec::with_capacity(data.len());

    for i in 0..data.len() {
        let start = i.saturating_sub(half);
        let end = (i + half + 1).min(data.len());
        let mut window: Vec<f32> = data[start..end].to_vec();
        window.sort_unstable_by(|a, b| a.total_cmp(b));
        result.push(window[window.len() / 2]);
    }

    result
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_median_filter_1d() {
        let data = vec![1.0, 5.0, 2.0, 8.0, 3.0];
        let filtered = median_filter_1d(&data, 3);
        assert_eq!(filtered.len(), 5);
        // Middle element with window [5, 2, 8] -> sorted [2, 5, 8] -> median = 5
        assert_eq!(filtered[2], 5.0);
    }

    #[test]
    fn test_median_filter_identity() {
        let data = vec![1.0, 2.0, 3.0];
        let filtered = median_filter_1d(&data, 1);
        assert_eq!(filtered, data);
    }

    #[test]
    fn test_median_filter_empty() {
        let data: Vec<f32> = vec![];
        let filtered = median_filter_1d(&data, 3);
        assert!(filtered.is_empty());
    }

    #[test]
    fn test_align_att_policy_no_weights() {
        let mut policy = AlignAttPolicy::new(vec![(3, 1), (3, 5)], 12, 7);
        let result = policy
            .should_stop(&[], &[1, 2, 3], 100)
            .unwrap();
        assert!(!result);
    }
}
