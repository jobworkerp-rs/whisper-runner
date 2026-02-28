// StreamingProcessor: main controller for streaming Whisper inference.
// Coordinates audio buffering, model inference, and token management.

use std::collections::HashSet;
use std::sync::{Arc, RwLock};

use anyhow::{anyhow, Result};
use candle_core::{Device, IndexOp, Tensor};
use candle_nn::ops::softmax;
use candle_transformers::models::whisper::{HOP_LENGTH, SAMPLE_RATE};
use candle_wrapper::models::token_id;
use tokenizers::Tokenizer;

use super::align_att::AlignAttPolicy;
use super::alignment_heads::{alignment_layer_indices, fallback_alignment_heads, get_alignment_heads};
use super::audio_buffer::StreamingAudioBuffer;
use super::hypothesis_buffer::{HypothesisBuffer, StreamingToken};
use super::local_agreement::LocalAgreementPolicy;
use super::{StreamingOutput, StreamingPolicy, StreamingSegment, WhisperModelForStreaming};
use crate::whisper::Task;
use crate::whisper::multilingual::detect_language_with_model;
use crate::whisper::token_utils::{build_suppress_tokens, resolve_special_tokens};

/// Configuration for streaming processing.
pub struct StreamingConfig {
    pub min_chunk_sec: f64,
    pub buffer_trimming_sec: f64,
    pub policy: StreamingPolicyType,
    pub align_att_stop_threshold: usize,
    pub confidence_threshold: f32,
    pub buffer_trimming_mode: BufferTrimmingMode,
    pub task: Task,
    pub language: Option<String>,
    pub no_speech_threshold: f32,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum StreamingPolicyType {
    AlignAtt,
    LocalAgreement,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum BufferTrimmingMode {
    Segment,
    Sentence,
}

impl Default for StreamingConfig {
    fn default() -> Self {
        Self {
            min_chunk_sec: 1.0,
            buffer_trimming_sec: 15.0,
            policy: StreamingPolicyType::AlignAtt,
            align_att_stop_threshold: 4,
            confidence_threshold: 0.95,
            buffer_trimming_mode: BufferTrimmingMode::Segment,
            task: Task::Transcribe,
            language: None,
            no_speech_threshold: 0.5,
        }
    }
}

/// Main streaming processor that coordinates all components.
pub struct StreamingProcessor {
    model: Arc<RwLock<dyn WhisperModelForStreaming>>,
    audio_buffer: StreamingAudioBuffer,
    hypothesis_buffer: HypothesisBuffer,
    policy: Option<Box<dyn StreamingPolicy>>,
    config: StreamingConfig,

    // Model-derived state
    alignment_layer_indices: Vec<usize>,
    suppress_tokens: Tensor,
    sot_token: u32,
    eot_token: u32,
    no_speech_token: u32,
    task_token: u32,
    no_timestamps_token: u32,
    language_token: Option<u32>,
    device: Device,
    tokenizer: Tokenizer,

    // Context tokens from previous trim for prompt carryover
    context_tokens: Vec<u32>,
    sot_prev_token: u32,

    // Absolute time of last committed output (for stalling detection)
    last_commit_time: f64,
}

impl StreamingProcessor {
    pub fn new(
        model: Arc<RwLock<dyn WhisperModelForStreaming>>,
        tokenizer: Tokenizer,
        device: Device,
        model_name: &str,
        config: StreamingConfig,
    ) -> Result<Self> {
        let (n_mel, n_decoder_layers, n_decoder_heads, use_align_att) = {
            let model_guard = model
                .read()
                .map_err(|e| anyhow!("failed to lock model: {}", e))?;
            let cfg = model_guard.config();
            let n_mel = cfg.num_mel_bins;
            let n_decoder_layers = cfg.decoder_layers;
            let n_decoder_heads = cfg.decoder_attention_heads;

            // Probe if cross-attention weights are available
            let use_align_att = config.policy == StreamingPolicyType::AlignAtt;
            (n_mel, n_decoder_layers, n_decoder_heads, use_align_att)
        };

        // Resolve alignment heads
        let alignment_heads = if use_align_att {
            get_alignment_heads(model_name)
                .unwrap_or_else(|| fallback_alignment_heads(n_decoder_layers, n_decoder_heads))
        } else {
            Vec::new()
        };
        let alignment_layer_idxs = alignment_layer_indices(&alignment_heads);

        // Create policy
        let policy: Box<dyn StreamingPolicy> = if use_align_att {
            Box::new(AlignAttPolicy::new(
                alignment_heads,
                config.align_att_stop_threshold,
                7, // median filter width
            ))
        } else {
            Box::new(LocalAgreementPolicy::new(config.confidence_threshold))
        };

        // Resolve special tokens
        let special = resolve_special_tokens(&tokenizer)?;
        let suppress_tokens = build_suppress_tokens(
            &model
                .read()
                .map_err(|e| anyhow!("failed to lock model: {}", e))?
                .config()
                .clone(),
            &tokenizer,
            false, // streaming mode does not use timestamps
            &device,
        )?;

        let task_token = match config.task {
            Task::Transcribe => special.transcribe_token,
            Task::Translate => special.translate_token,
        };

        // Resolve language token if specified
        let language_token = config
            .language
            .as_ref()
            .map(|lang| token_id(&tokenizer, &format!("<|{lang}|>")))
            .transpose()?;

        let audio_buffer = StreamingAudioBuffer::new(16000, n_mel)?;

        Ok(Self {
            model,
            audio_buffer,
            hypothesis_buffer: HypothesisBuffer::new(),
            policy: Some(policy),
            config,
            alignment_layer_indices: alignment_layer_idxs,
            suppress_tokens,
            sot_token: special.sot_token,
            eot_token: special.eot_token,
            no_speech_token: special.no_speech_token,
            task_token,
            no_timestamps_token: special.no_timestamps_token,
            language_token,
            device,
            tokenizer,
            context_tokens: Vec::new(),
            sot_prev_token: special.sot_prev_token,
            last_commit_time: 0.0,
        })
    }

    /// Append PCM samples to the audio buffer.
    pub fn append_pcm(&mut self, samples: &[f32]) -> Result<()> {
        self.audio_buffer.append_pcm(samples)
    }

    /// Feed PCM samples and run inference once if enough audio has accumulated.
    /// PCM is appended to the buffer, then `process_chunk()` checks if `min_chunk_sec`
    /// has been reached before running the encoder/decoder.
    pub fn feed_pcm_and_process(&mut self, samples: &[f32]) -> Result<Option<StreamingOutput>> {
        self.append_pcm(samples)?;
        self.process_chunk()
    }

    /// Process accumulated audio if enough has been buffered.
    /// Returns None if min_chunk_sec not reached yet.
    pub fn process_chunk(&mut self) -> Result<Option<StreamingOutput>> {
        // Check minimum chunk duration
        if self.audio_buffer.duration() < self.config.min_chunk_sec {
            return Ok(None);
        }

        let mel = self.audio_buffer.get_mel_tensor(&self.device)?;
        let content_frames = self.audio_buffer.content_frames();

        // Run inference
        let (tokens, probs, prefix_len) = {
            let mut model_guard = self
                .model
                .write()
                .map_err(|e| anyhow!("failed to lock model: {}", e))?;

            model_guard.reset_kv_cache();
            let audio_features = model_guard.encoder_forward(&mel, true)?;

            // Language detection on first chunk if needed
            if self.language_token.is_none() && self.config.language.is_none() {
                let lang_token = detect_language_with_model(
                    &mut *model_guard,
                    &self.tokenizer,
                    &mel,
                )?;
                self.language_token = Some(lang_token);
            }

            // Temporarily take policy out to allow mutable access in decode loop
            let mut policy = self.policy.take()
                .ok_or_else(|| anyhow!("policy is not available"))?;
            policy.prepare_decode();
            let result = self.decode_streaming(
                &mut *model_guard,
                &audio_features,
                content_frames,
                &mut *policy,
            );
            self.policy = Some(policy);
            result?
        };

        // Reject decode results with excessive repetition (compression ratio guard)
        let prefix_len = prefix_len.min(tokens.len());
        let content_tokens = &tokens[prefix_len..];
        if content_tokens.len() >= 4 {
            let unique: HashSet<u32> = content_tokens.iter().copied().collect();
            let ratio = unique.len() as f32 / content_tokens.len() as f32;
            if ratio < 0.3 {
                tracing::warn!(
                    "Rejecting repetitive decode: unique_ratio={:.2} ({}/{})",
                    ratio,
                    unique.len(),
                    content_tokens.len(),
                );
                let tentative_ids: Vec<u32> = self
                    .hypothesis_buffer
                    .get_tentative()
                    .iter()
                    .map(|t| t.token_id)
                    .collect();
                let tentative_text = self
                    .tokenizer
                    .decode(&tentative_ids, true)
                    .unwrap_or_default();
                let current_offset =
                    self.audio_buffer.buffer_time_offset() + self.audio_buffer.duration();
                return Ok(Some(StreamingOutput {
                    new_confirmed_segments: Vec::new(),
                    tentative_text,
                    current_offset,
                    is_final: false,
                }));
            }
        }

        // Get token frames for timestamp computation
        let token_frames = self.policy.as_ref()
            .and_then(|p| p.last_token_frames())
            .map(|f| f.to_vec());
        let time_offset = self.audio_buffer.buffer_time_offset();
        let buffer_duration = self.audio_buffer.duration();
        const FRAME_DURATION_SEC: f64 = HOP_LENGTH as f64 / SAMPLE_RATE as f64;

        let streaming_tokens: Vec<StreamingToken> = tokens
            .iter()
            .zip(probs.iter())
            .enumerate()
            .filter(|(idx, _)| *idx >= prefix_len) // skip prefix by index
            .filter(|(_, (t, _))| **t != self.eot_token)
            .map(|(idx, (t, p))| {
                // Leave text empty; batch-decode at output time to avoid
                // broken multi-byte characters (e.g. Japanese BPE tokens).
                let text = String::new();

                // `idx` is the position in the full token sequence (including prefix).
                // `token_frames` covers all positions (prefix + content), so idx
                // directly indexes into token_frames without offset adjustment.
                let (start, end) = if let Some(ref frames) = token_frames {
                    let s = frames.get(idx).map(|&f| {
                        time_offset + f as f64 * FRAME_DURATION_SEC
                    }).unwrap_or(0.0);
                    let e = frames.get(idx + 1).map(|&f| {
                        time_offset + f as f64 * FRAME_DURATION_SEC
                    }).unwrap_or(time_offset + buffer_duration);
                    (s, e)
                } else {
                    (0.0, 0.0)
                };

                StreamingToken {
                    token_id: *t,
                    text,
                    confidence: *p,
                    start,
                    end,
                }
            })
            .collect();

        // Route through HypothesisBuffer for LCP-based commit
        self.hypothesis_buffer.insert(streaming_tokens);
        if let Some(ref mut policy) = self.policy {
            policy.commit_tokens(&mut self.hypothesis_buffer)?;
        }

        let new_committed = self.hypothesis_buffer.pop_committed();

        let new_segments = if !new_committed.is_empty() {
            let mut ids: Vec<u32> = new_committed.iter().map(|t| t.token_id).collect();
            let mut text = self.tokenizer.decode(&ids, true).unwrap_or_default();

            // Return trailing tokens that produce U+FFFD (incomplete multi-byte boundary)
            if text.contains('\u{FFFD}') {
                let max_pop = 4;
                let mut popped = 0;
                while !ids.is_empty() && text.contains('\u{FFFD}') && popped < max_pop {
                    ids.pop();
                    popped += 1;
                    text = self.tokenizer.decode(&ids, true).unwrap_or_default();
                }
                let tokens_to_return = new_committed.len() - ids.len();
                if tokens_to_return > 0 {
                    self.hypothesis_buffer.uncommit_last(tokens_to_return);
                }
            }

            if !ids.is_empty() {
                let seg_start = new_committed.first().map(|t| t.start).unwrap_or(0.0);
                let seg_end = new_committed.get(ids.len().saturating_sub(1))
                    .map(|t| t.end)
                    .unwrap_or(seg_start);
                let segment = StreamingSegment {
                    start: seg_start,
                    duration: seg_end - seg_start,
                    text,
                };
                vec![segment]
            } else {
                Vec::new()
            }
        } else {
            Vec::new()
        };

        // Get tentative after uncommit_last may have modified the buffer
        let tentative = self.hypothesis_buffer.get_tentative();
        let tentative_ids: Vec<u32> = tentative.iter().map(|t| t.token_id).collect();
        let tentative_text = self.tokenizer.decode(&tentative_ids, true).unwrap_or_default();

        let current_offset =
            self.audio_buffer.buffer_time_offset() + self.audio_buffer.duration();

        // Stalling detection: if no committed tokens for too long, reset
        if !new_committed.is_empty() {
            self.last_commit_time = current_offset;
        } else if self.last_commit_time > 0.0
            && current_offset - self.last_commit_time > self.config.buffer_trimming_sec
        {
            tracing::warn!(
                "Stalling detected: no committed tokens for {:.1}s, resetting buffer",
                current_offset - self.last_commit_time,
            );
            // Save context before reset
            let committed = self.hypothesis_buffer.get_committed();
            let max_context = 200;
            let ctx_start = committed.len().saturating_sub(max_context);
            self.context_tokens = committed[ctx_start..]
                .iter()
                .map(|t| t.token_id)
                .collect();
            self.audio_buffer.trim_before(current_offset);
            self.hypothesis_buffer.reset();
            if let Some(ref mut policy) = self.policy {
                policy.reset();
            }
            self.last_commit_time = current_offset;
        }

        // Buffer trimming
        self.trim_buffer_if_needed()?;

        Ok(Some(StreamingOutput {
            new_confirmed_segments: new_segments,
            tentative_text,
            current_offset,
            is_final: false,
        }))
    }

    /// Finalize the stream: commit all remaining tentative tokens.
    pub fn finish(&mut self) -> Result<StreamingOutput> {
        // Flush any remaining samples from the resampler
        self.audio_buffer.flush_resampler()?;

        let mut final_segments = Vec::new();

        // Flush all remaining tokens from hypothesis buffer
        self.hypothesis_buffer.flush_all();
        let new_committed = self.hypothesis_buffer.pop_committed();

        if !new_committed.is_empty() {
            let ids: Vec<u32> = new_committed.iter().map(|t| t.token_id).collect();
            let text = self.tokenizer.decode(&ids, true).unwrap_or_default();
            let seg_start = new_committed.first().map(|t| t.start).unwrap_or(0.0);
            let seg_end = new_committed.last().map(|t| t.end).unwrap_or(seg_start);
            let segment = StreamingSegment {
                start: seg_start,
                duration: seg_end - seg_start,
                text,
            };
            final_segments.push(segment);
        }

        let current_offset =
            self.audio_buffer.buffer_time_offset() + self.audio_buffer.duration();

        Ok(StreamingOutput {
            new_confirmed_segments: final_segments,
            tentative_text: String::new(),
            current_offset,
            is_final: true,
        })
    }

    /// Reset for a new streaming session.
    pub fn reset(&mut self) -> Result<()> {
        self.audio_buffer.reset();
        self.hypothesis_buffer.reset();
        if let Some(ref mut policy) = self.policy {
            policy.reset();
        }
        self.context_tokens.clear();
        self.language_token = None;
        self.last_commit_time = 0.0;
        Ok(())
    }

    /// Internal: greedy decode with AlignAtt stop condition and repetition detection.
    /// Returns (tokens, probs, prefix_len) where prefix_len is the number of
    /// non-content prefix tokens (sot, context, lang, task, notimestamps).
    fn decode_streaming(
        &self,
        model: &mut dyn WhisperModelForStreaming,
        audio_features: &Tensor,
        content_frames: usize,
        policy: &mut dyn StreamingPolicy,
    ) -> Result<(Vec<u32>, Vec<f32>, usize)> {
        let max_tokens = model.config().max_target_positions / 2;
        // Limit decoded tokens proportional to audio content
        // ~6.25 tokens per second of audio is a generous upper bound for Whisper
        let content_sec = content_frames as f64 * HOP_LENGTH as f64 / SAMPLE_RATE as f64;
        let max_tokens_for_content = ((content_sec * 8.0) as usize).max(10).min(max_tokens);

        // Build initial token sequence with optional context carryover
        let mut tokens = vec![self.sot_token];
        if !self.context_tokens.is_empty() {
            tokens.push(self.sot_prev_token);
            tokens.extend_from_slice(&self.context_tokens);
        }
        if let Some(lang_token) = self.language_token {
            tokens.push(lang_token);
        }
        tokens.push(self.task_token);
        tokens.push(self.no_timestamps_token);
        let prefix_len = tokens.len();

        let mut probs = vec![1.0f32; tokens.len()]; // placeholder probs for prefix tokens

        tracing::debug!(
            "decode_streaming: content_frames={}, content_sec={:.2}, max_tokens_for_content={}, alignment_layers={:?}",
            content_frames, content_sec, max_tokens_for_content, self.alignment_layer_indices,
        );

        for step in 0..max_tokens_for_content {
            let tokens_t = Tensor::new(tokens.as_slice(), &self.device)?;
            let tokens_t = tokens_t.unsqueeze(0)?;
            let flush = step == 0;

            let (ys, attn_weights) = if !self.alignment_layer_indices.is_empty() {
                let (ys, weights) = model.decoder_forward_with_cross_attn(
                    &tokens_t,
                    audio_features,
                    flush,
                    &self.alignment_layer_indices,
                )?;
                (ys, weights)
            } else {
                let ys = model.decoder_forward(&tokens_t, audio_features, flush)?;
                (ys, Vec::new())
            };

            // Get logits for the last token position
            let (_, seq_len, _) = ys.dims3()?;
            let logits = model
                .decoder_final_linear(&ys.i((..1, seq_len - 1..))?)?
                .i(0)?
                .i(0)?;

            // No-speech detection on the first decoding step
            if step == 0 && self.config.no_speech_threshold > 0.0 {
                let no_speech_prob = softmax(&logits, candle_core::D::Minus1)?
                    .i(self.no_speech_token as usize)?
                    .to_scalar::<f32>()?;
                if no_speech_prob > self.config.no_speech_threshold {
                    tracing::debug!(
                        "no_speech detected: prob={:.3}, threshold={:.3}",
                        no_speech_prob,
                        self.config.no_speech_threshold,
                    );
                    return Ok((vec![], vec![], 0));
                }
            }

            // Apply suppress tokens
            let logits = logits.broadcast_add(&self.suppress_tokens)?;

            // Greedy decode (temperature=0)
            let logits_v: Vec<f32> = logits.to_vec1()?;
            let next_token = logits_v
                .iter()
                .enumerate()
                .max_by(|(_, u), (_, v)| u.total_cmp(v))
                .map(|(i, _)| i as u32)
                .unwrap_or(self.eot_token);

            if next_token == self.eot_token {
                tracing::debug!("decode_streaming: EOT at step {}", step);
                break;
            }

            // AlignAtt stop: check before pushing token (spec 5.6 Step 7e)
            if !attn_weights.is_empty() {
                if policy.should_stop(&attn_weights, &tokens, content_frames)? {
                    tracing::debug!(
                        "AlignAtt should_stop=true at step {}, content_frames={}",
                        step,
                        content_frames,
                    );
                    break;
                }
            }

            // Compute token probability
            let prob = softmax(&logits, candle_core::D::Minus1)?
                .i(next_token as usize)?
                .to_scalar::<f32>()?;

            tokens.push(next_token);
            probs.push(prob);

            // Repetition detection: check if the last N tokens form a repeating pattern
            let decoded_tokens = &tokens[prefix_len..];
            if decoded_tokens.len() >= 6 {
                if let Some(repeat_len) = detect_repetition(decoded_tokens, 3) {
                    // Truncate to keep only the first occurrence of the repeated pattern
                    let keep = prefix_len + (decoded_tokens.len() - repeat_len * 2);
                    tracing::debug!(
                        "Repetition detected at step {}: pattern_len={}, truncating to {} tokens",
                        step, repeat_len, keep,
                    );
                    tokens.truncate(keep);
                    probs.truncate(keep);
                    break;
                }
            }

            if tokens.len() > model.config().max_target_positions {
                break;
            }
        }

        Ok((tokens, probs, prefix_len))
    }

    fn trim_buffer_if_needed(&mut self) -> Result<()> {
        if self.audio_buffer.duration() <= self.config.buffer_trimming_sec {
            return Ok(());
        }

        // Save context tokens from committed text before trimming
        let committed = self.hypothesis_buffer.get_committed();
        let max_context = 200;
        let start = committed.len().saturating_sub(max_context);
        self.context_tokens = committed[start..]
            .iter()
            .map(|t| t.token_id)
            .collect();

        // Trim at last committed token boundary when possible
        let trim_to = if let Some(last) = committed.last() {
            if last.end > self.audio_buffer.buffer_time_offset() {
                last.end
            } else {
                self.mechanical_trim_point()
            }
        } else {
            self.mechanical_trim_point()
        };

        self.audio_buffer.trim_before(trim_to);
        // Use trim_before instead of reset to preserve LCP matching state
        self.hypothesis_buffer.trim_before(trim_to);
        if let Some(ref mut policy) = self.policy {
            policy.reset();
        }
        tracing::debug!(
            "Buffer trimmed: new offset={:.2}s, remaining duration={:.2}s, context_tokens={}",
            self.audio_buffer.buffer_time_offset(),
            self.audio_buffer.duration(),
            self.context_tokens.len(),
        );
        Ok(())
    }

    fn mechanical_trim_point(&self) -> f64 {
        let keep = match self.config.buffer_trimming_mode {
            BufferTrimmingMode::Segment => self.config.min_chunk_sec,
            BufferTrimmingMode::Sentence => self.config.min_chunk_sec * 2.0,
        };
        self.audio_buffer.buffer_time_offset() + self.audio_buffer.duration() - keep
    }
}

/// Detect if the token sequence ends with a repeating pattern.
/// Returns the pattern length if a pattern of length 1..=max_check repeats
/// at least `min_repeats` times at the end of the sequence.
fn detect_repetition(tokens: &[u32], min_repeats: usize) -> Option<usize> {
    let len = tokens.len();
    // Check pattern lengths from 1 to len/min_repeats
    let max_pattern_len = len / min_repeats;
    for pattern_len in 1..=max_pattern_len.min(8) {
        let pattern = &tokens[len - pattern_len..];
        let mut repeats = 1;
        let mut pos = len - pattern_len;
        while pos >= pattern_len {
            pos -= pattern_len;
            if &tokens[pos..pos + pattern_len] == pattern {
                repeats += 1;
                if repeats >= min_repeats {
                    return Some(pattern_len);
                }
            } else {
                break;
            }
        }
    }
    None
}
