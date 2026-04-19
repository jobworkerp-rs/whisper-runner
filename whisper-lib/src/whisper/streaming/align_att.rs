// AlignAtt streaming policy: attention-guided stop detection.
// Based on Simul-Whisper paper's alignment head analysis.

use super::dtw::{dtw, dtw_path_to_timestamps};
use super::hypothesis_buffer::{HypothesisBuffer, StreamingToken};
use super::StreamingPolicy;
use anyhow::Result;
use candle_core::{IndexOp, Tensor};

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
    /// Confidence threshold for early commit of high-confidence tokens
    confidence_threshold: Option<f32>,
    /// True when the last should_stop() detected a rewind (hallucination).
    /// commit_tokens() discards the decode result instead of committing garbage.
    last_was_rewind: bool,
}

impl AlignAttPolicy {
    pub fn new(
        alignment_heads: Vec<(usize, usize)>,
        stop_threshold_frames: usize,
        median_filter_width: usize,
        confidence_threshold: Option<f32>,
    ) -> Self {
        Self {
            alignment_heads,
            stop_threshold_frames,
            median_filter_width,
            last_attend_frame: -1,
            rewind_threshold: 200,
            last_token_frames: None,
            confidence_threshold,
            last_was_rewind: false,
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
                let head_attn = weights_data.i((0, ah, .., ..))?.to_vec2::<f32>()?;

                // For each token position, compute the argmax frame
                if head_attn.len() < seq_len {
                    tracing::warn!(
                        "attention rows ({}) < seq_len ({}), skipping head",
                        head_attn.len(),
                        seq_len
                    );
                    continue;
                }
                let mut positions = Vec::with_capacity(seq_len);
                for row in &head_attn[..seq_len] {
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

    /// Compute DTW-based per-token timestamps from cross-attention weights.
    /// Ported from Python timing.py find_alignment().
    pub fn compute_dtw_timestamps(
        &self,
        attention_weights: &[(usize, Tensor)],
        n_content_tokens: usize,
        prefix_len: usize,
        time_offset: f64,
        num_content_frames: usize,
    ) -> Result<Option<Vec<(f64, f64)>>> {
        if attention_weights.is_empty() || n_content_tokens == 0 || num_content_frames == 0 {
            return Ok(None);
        }

        let mut head_matrices: Vec<Vec<Vec<f32>>> = Vec::new();

        // Step 1-2: Extract alignment head attention, apply softmax + z-score + median filter
        for (layer_idx, weights) in attention_weights {
            let weights_data = weights.to_dtype(candle_core::DType::F32)?;
            let dims = weights_data.dims4()?;
            let n_heads = dims.1;
            let seq_len = dims.2;
            let source_len = dims.3;

            for &(al, ah) in &self.alignment_heads {
                if al != *layer_idx || ah >= n_heads {
                    continue;
                }

                // Extract (seq_len, source_len) for this head
                let head_attn = weights_data.i((0, ah, .., ..))?.to_vec2::<f32>()?;

                // Build (n_content_tokens, num_content_frames) matrix
                let mut matrix = Vec::with_capacity(n_content_tokens);
                for ci in 0..n_content_tokens {
                    let t = prefix_len + ci;
                    if t >= seq_len {
                        break;
                    }
                    let row = &head_attn[t];
                    let frame_end = num_content_frames.min(source_len);

                    // Z-score normalize
                    let slice = &row[..frame_end];
                    let mean: f32 = slice.iter().sum::<f32>() / slice.len().max(1) as f32;
                    let var: f32 = slice.iter().map(|x| (x - mean).powi(2)).sum::<f32>()
                        / slice.len().max(1) as f32;
                    let std = var.sqrt().max(1e-8);
                    let normalized: Vec<f32> = slice.iter().map(|x| (x - mean) / std).collect();

                    // Median filter
                    let filtered = median_filter_1d(&normalized, self.median_filter_width);
                    matrix.push(filtered);
                }
                if !matrix.is_empty() {
                    head_matrices.push(matrix);
                }
            }
        }

        if head_matrices.is_empty() {
            return Ok(None);
        }

        // Step 3: Average across heads → (n_tokens, n_frames)
        let n_tokens = head_matrices[0].len();
        let n_frames = head_matrices[0].first().map(|r| r.len()).unwrap_or(0);
        if n_tokens == 0 || n_frames == 0 {
            return Ok(None);
        }

        let mut avg_matrix: Vec<Vec<f32>> = vec![vec![0.0; n_frames]; n_tokens];
        for mat in &head_matrices {
            for (ti, row) in mat.iter().enumerate() {
                if ti >= n_tokens {
                    break;
                }
                for (fi, &val) in row.iter().enumerate() {
                    if fi >= n_frames {
                        break;
                    }
                    avg_matrix[ti][fi] += val;
                }
            }
        }
        let n_heads = head_matrices.len() as f32;
        for row in &mut avg_matrix {
            for v in row.iter_mut() {
                *v /= n_heads;
            }
        }

        // Step 4: DTW with negated matrix (high attention = low cost)
        let neg_matrix: Vec<Vec<f32>> = avg_matrix
            .iter()
            .map(|row| row.iter().map(|v| -v).collect())
            .collect();
        let (text_indices, time_indices) = dtw(&neg_matrix);

        if text_indices.is_empty() {
            return Ok(None);
        }

        // Step 5: Convert DTW path to per-token timestamps
        let timestamps = dtw_path_to_timestamps(
            &text_indices,
            &time_indices,
            n_tokens,
            n_frames,
            time_offset,
        );

        Ok(Some(timestamps))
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
                            last,
                            frame,
                            self.rewind_threshold,
                        );
                        self.last_was_rewind = true;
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
                        frame,
                        buffer_content_frames,
                        remaining,
                        self.stop_threshold_frames,
                    );
                }
                Ok(should_stop)
            }
            None => Ok(false),
        }
    }

    fn commit_tokens(
        &mut self,
        hypothesis_buffer: &mut HypothesisBuffer,
    ) -> Result<Vec<StreamingToken>> {
        if self.last_was_rewind {
            tracing::debug!(
                "AlignAtt rewind: discarding decode result, preserving buffer for next round"
            );
            hypothesis_buffer.discard_new();
            return Ok(Vec::new());
        }
        Ok(hypothesis_buffer.flush_with_confidence(self.confidence_threshold))
    }

    fn prepare_decode(&mut self) {
        // Reset per-decode-call state so rewind detection only works
        // within a single decode loop, not across decode calls
        self.last_attend_frame = -1;
        self.last_was_rewind = false;
    }

    fn reset(&mut self) {
        self.last_attend_frame = -1;
        self.last_token_frames = None;
        self.last_was_rewind = false;
    }

    fn last_token_frames(&self) -> Option<&[usize]> {
        self.last_token_frames.as_deref()
    }

    fn compute_dtw_timestamps(
        &self,
        attention_weights: &[(usize, Tensor)],
        n_content_tokens: usize,
        prefix_len: usize,
        time_offset: f64,
        num_content_frames: usize,
    ) -> Result<Option<Vec<(f64, f64)>>> {
        self.compute_dtw_timestamps(
            attention_weights,
            n_content_tokens,
            prefix_len,
            time_offset,
            num_content_frames,
        )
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
        let mut policy = AlignAttPolicy::new(vec![(3, 1), (3, 5)], 12, 7, None);
        let result = policy.should_stop(&[], &[1, 2, 3], 100).unwrap();
        assert!(!result);
    }

    #[test]
    fn test_rewind_flag_initialized_false() {
        let policy = AlignAttPolicy::new(vec![(3, 1)], 12, 7, None);
        assert!(!policy.last_was_rewind);
    }

    #[test]
    fn test_rewind_flag_reset_by_prepare_decode() {
        let mut policy = AlignAttPolicy::new(vec![(3, 1)], 12, 7, None);
        policy.last_was_rewind = true;
        policy.prepare_decode();
        assert!(!policy.last_was_rewind);
    }

    #[test]
    fn test_rewind_flag_reset_by_reset() {
        let mut policy = AlignAttPolicy::new(vec![(3, 1)], 12, 7, None);
        policy.last_was_rewind = true;
        policy.reset();
        assert!(!policy.last_was_rewind);
    }
}
