// StreamingProcessor: main controller for streaming Whisper inference.
// Coordinates audio buffering, model inference, and token management.

use std::collections::HashSet;
use std::sync::{Arc, RwLock};

use anyhow::{Result, anyhow};
use candle_core::{Device, IndexOp, Tensor};
use candle_nn::ops::softmax;
use candle_transformers::models::whisper::{HOP_LENGTH, SAMPLE_RATE};
use candle_wrapper::models::token_id;
use tokenizers::Tokenizer;

use crate::whisper::device::bind_device_to_current_thread;

use super::align_att::AlignAttPolicy;
use super::alignment_heads::{
    alignment_layer_indices, fallback_alignment_heads, get_alignment_heads,
};
use super::audio_buffer::StreamingAudioBuffer;
use super::hypothesis_buffer::{HypothesisBuffer, StreamingToken};
use super::local_agreement::LocalAgreementPolicy;
use super::segment_decoder::SegmentDecoder;
use super::{StreamingOutput, StreamingPolicy, StreamingSegment, WhisperModelForStreaming};
use crate::whisper::Task;
use crate::whisper::multilingual::detect_language_with_model;
use crate::whisper::token_utils::{build_suppress_tokens, resolve_special_tokens};

/// Result of `decode_streaming`: (tokens, probs, prefix_len, attn_weights).
type DecodeStreamingResult = (Vec<u32>, Vec<f32>, usize, Vec<(usize, Tensor)>);

/// Configuration for streaming processing.
#[derive(Debug, Clone)]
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
            confidence_threshold: 0.0,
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

    // All committed tokens (Python's OnlineASRProcessor.committed)
    committed: Vec<StreamingToken>,
    // Context tokens for decoder prompt carryover
    context_tokens: Vec<u32>,
    sot_prev_token: u32,

    // Max context tokens derived from model's max_target_positions
    max_context_tokens: usize,

    // Absolute time of last committed output (for stalling detection)
    last_commit_time: f64,

    // Counts down after buffer trim to enable aggressive overlap detection for several rounds
    post_trim_guard_rounds: u32,

    segment_decoder: SegmentDecoder,
}

impl Drop for StreamingProcessor {
    fn drop(&mut self) {
        // `suppress_tokens` lives on the device; a session may end on a
        // thread that never bound the CUDA context.
        if let Err(e) = bind_device_to_current_thread(&self.device) {
            tracing::warn!("failed to bind CUDA context before dropping streaming processor: {e}");
        }
    }
}

impl StreamingProcessor {
    pub fn new(
        model: Arc<RwLock<dyn WhisperModelForStreaming>>,
        tokenizer: Tokenizer,
        device: Device,
        model_name: &str,
        config: StreamingConfig,
        // Source PCM sample rate. When != Whisper's 16 kHz, the audio buffer
        // constructs an internal StreamingResampler so callers may feed raw
        // chunks without pre-resampling.
        source_sample_rate: u32,
    ) -> Result<Self> {
        let (n_mel, n_decoder_layers, n_decoder_heads, use_align_att, max_context_tokens) = {
            let model_guard = model
                .read()
                .map_err(|e| anyhow!("failed to lock model: {}", e))?;
            let cfg = model_guard.config();
            let n_mel = cfg.num_mel_bins;
            let n_decoder_layers = cfg.decoder_layers;
            let n_decoder_heads = cfg.decoder_attention_heads;

            // Probe if cross-attention weights are available
            let use_align_att = config.policy == StreamingPolicyType::AlignAtt;

            // Model-based hard limit only; soft limit is 200-char (applied in build_prompt)
            let max_ctx = cfg.max_target_positions.saturating_sub(55);
            (
                n_mel,
                n_decoder_layers,
                n_decoder_heads,
                use_align_att,
                max_ctx,
            )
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
                Some(config.confidence_threshold).filter(|&t| t > 0.0),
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

        let audio_buffer = StreamingAudioBuffer::new(source_sample_rate, n_mel)?;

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
            committed: Vec::new(),
            context_tokens: Vec::new(),
            sot_prev_token: special.sot_prev_token,
            max_context_tokens,
            last_commit_time: 0.0,
            post_trim_guard_rounds: 0,
            segment_decoder: SegmentDecoder::default(),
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

    /// Build decoder prompt from committed tokens (Python's prompt() method).
    /// Returns token IDs from committed text that falls outside the current audio buffer,
    /// limited by Python-compatible 200-char soft limit and model hard limit.
    fn build_prompt(&self) -> Vec<u32> {
        let buffer_offset = self.audio_buffer.buffer_time_offset();
        // Tokens whose end <= buffer_offset are "outside" the current audio buffer
        // and serve as context prompt (Python: committed[:k] where committed[k-1].end > buffer_time_offset)
        let mut k = self.committed.len();
        while k > 0 && self.committed[k - 1].end > buffer_offset {
            k -= 1;
        }
        let prompt_tokens = &self.committed[..k];

        // Python-compatible 200-char limit (counted backwards from end)
        let max_chars = 200;
        let mut char_count = 0usize;
        let mut start_by_chars = prompt_tokens.len();
        while start_by_chars > 0 {
            let token_len = prompt_tokens[start_by_chars - 1].text.chars().count();
            if char_count + token_len + 1 > max_chars {
                break;
            }
            char_count += token_len + 1;
            start_by_chars -= 1;
        }

        // Also apply model hard limit (max_target_positions - 55)
        let start_by_model = prompt_tokens.len().saturating_sub(self.max_context_tokens);
        let start = start_by_chars.max(start_by_model);

        prompt_tokens[start..].iter().map(|t| t.token_id).collect()
    }

    /// Process accumulated audio if enough has been buffered.
    /// Returns None if min_chunk_sec not reached yet.
    pub fn process_chunk(&mut self) -> Result<Option<StreamingOutput>> {
        // Check minimum chunk duration
        if self.audio_buffer.duration() < self.config.min_chunk_sec {
            return Ok(None);
        }

        // Hard cap: Whisper's encoder positional embedding is fixed at
        // 1500 frames (= 30 s of 16 kHz audio). If buffer_trimming_sec is
        // mis-tuned, the trim cycle gets blocked by an absent commit, or
        // the caller hands us a long PCM in one go, the buffer can grow
        // past this limit and `encoder_forward` would panic with a
        // narrow-out-of-range error. Force a tail-keep trim before
        // touching the encoder so the call always sees ≤ CHUNK_LENGTH of
        // audio. The discarded prefix is treated like apply_backlog_drop:
        // commits and tentative tokens are kept, the buffer's
        // `buffer_time_offset` advances by the dropped duration.
        const ENCODER_TAIL_MARGIN_SEC: f64 = 1.0;
        let cap_sec = (crate::whisper::CHUNK_LENGTH as f64 - ENCODER_TAIL_MARGIN_SEC).max(1.0);
        if self.audio_buffer.duration() > cap_sec {
            let drop_to =
                self.audio_buffer.buffer_time_offset() + (self.audio_buffer.duration() - cap_sec);
            tracing::warn!(
                "process_chunk: buffer {:.2}s exceeded encoder cap {:.2}s; trimming prefix to {:.2}s",
                self.audio_buffer.duration(),
                cap_sec,
                drop_to,
            );
            self.hypothesis_buffer.trim_committed_before(drop_to);
            self.hypothesis_buffer.trim_tentative_before(drop_to);
            self.audio_buffer.trim_before(drop_to);
            if let Some(ref mut policy) = self.policy {
                policy.reset();
            }
        }

        // Build prompt from committed tokens (Python's prompt())
        self.context_tokens = self.build_prompt();

        let mel = self.audio_buffer.get_mel_tensor(&self.device)?;
        let content_frames = self.audio_buffer.content_frames();

        // Run inference
        let (tokens, probs, prefix_len, attn_weights) = {
            let mut model_guard = self
                .model
                .write()
                .map_err(|e| anyhow!("failed to lock model: {}", e))?;

            model_guard.reset_kv_cache();
            let audio_features = model_guard.encoder_forward(&mel, true)?;

            // Language detection on first chunk if needed
            if self.language_token.is_none() && self.config.language.is_none() {
                let lang_token =
                    detect_language_with_model(&mut *model_guard, &self.tokenizer, &mel)?;
                self.language_token = Some(lang_token);
            }

            // Temporarily take policy out to allow mutable access in decode loop
            let mut policy = self
                .policy
                .take()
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

        // Minimum content token guard: very few tokens (e.g., from early AlignAtt stop)
        // have unreliable DTW timestamps — skip entire round to avoid garbage commits.
        const MIN_CONTENT_TOKENS: usize = 8;
        let content_count = content_tokens
            .iter()
            .filter(|t| **t != self.eot_token)
            .count();
        if content_count > 0 && content_count < MIN_CONTENT_TOKENS {
            tracing::debug!(
                "Skipping round: only {} content tokens (min={})",
                content_count,
                MIN_CONTENT_TOKENS,
            );
            return Ok(Some(self.build_tentative_output()));
        }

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
                return Ok(Some(self.build_tentative_output()));
            }
        }

        // Compute DTW-based timestamps (preferred) or fall back to argmax frames
        let time_offset = self.audio_buffer.buffer_time_offset();
        let buffer_duration = self.audio_buffer.duration();
        let content_token_count = tokens[prefix_len..]
            .iter()
            .filter(|t| **t != self.eot_token)
            .count();

        let dtw_timestamps = self.policy.as_ref().and_then(|p| {
            p.compute_dtw_timestamps(
                &attn_weights,
                content_token_count,
                prefix_len,
                time_offset,
                content_frames,
            )
            .ok()
            .flatten()
        });

        if let Some(ref ts) = dtw_timestamps {
            tracing::debug!(
                "DTW timestamps: n_tokens={}, time_offset={:.2}, content_frames={}, first={:?}, last={:?}",
                ts.len(),
                time_offset,
                content_frames,
                ts.first(),
                ts.last(),
            );
        } else {
            tracing::debug!("DTW timestamps unavailable, using fallback");
        }

        let token_frames = if dtw_timestamps.is_none() {
            self.policy
                .as_ref()
                .and_then(|p| p.last_token_frames())
                .map(|f| f.to_vec())
        } else {
            None
        };
        const FRAME_DURATION_SEC: f64 = HOP_LENGTH as f64 / SAMPLE_RATE as f64;

        let mut content_idx = 0usize;
        let streaming_tokens: Vec<StreamingToken> = tokens
            .iter()
            .zip(probs.iter())
            .enumerate()
            .filter(|(idx, _)| *idx >= prefix_len) // skip prefix by index
            .filter(|(_, (t, _))| **t != self.eot_token)
            .map(|(idx, (t, p))| {
                let text = self.tokenizer.decode(&[*t], true).unwrap_or_default();

                let (start, end) = if let Some(ref ts) = dtw_timestamps {
                    // DTW-based timestamps
                    let pair = ts.get(content_idx).copied().unwrap_or((0.0, 0.0));
                    content_idx += 1;
                    pair
                } else if let Some(ref frames) = token_frames {
                    // Fallback: argmax frame-based timestamps
                    let s = frames
                        .get(idx)
                        .map(|&f| time_offset + f as f64 * FRAME_DURATION_SEC)
                        .unwrap_or(0.0);
                    let e = frames
                        .get(idx + 1)
                        .map(|&f| time_offset + f as f64 * FRAME_DURATION_SEC)
                        .unwrap_or(time_offset + buffer_duration);
                    content_idx += 1;
                    (s, e)
                } else {
                    content_idx += 1;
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

        // Insert into hypothesis buffer and flush via policy (LCP matching)
        self.hypothesis_buffer.insert(streaming_tokens);
        let new_committed = if let Some(ref mut policy) = self.policy {
            policy.commit_tokens(&mut self.hypothesis_buffer)?
        } else {
            self.hypothesis_buffer.flush()
        };

        let mut new_segments = Vec::new();
        let has_new_commit = self.emit_committed(new_committed, true, &mut new_segments);

        // Get tentative text
        let tentative = self.hypothesis_buffer.get_tentative();
        let tentative_ids: Vec<u32> = tentative.iter().map(|t| t.token_id).collect();
        let mut tentative_text = self
            .tokenizer
            .decode(&tentative_ids, true)
            .unwrap_or_default();

        let current_offset = self.current_time_offset();

        // Stalling detection: if no committed tokens for too long, reset
        if has_new_commit {
            self.last_commit_time = current_offset;
        } else if self.last_commit_time > 0.0
            && current_offset - self.last_commit_time > self.config.buffer_trimming_sec
        {
            tracing::warn!(
                "Stalling detected: no committed tokens for {:.1}s, resetting buffer",
                current_offset - self.last_commit_time,
            );
            // Rescue tentative tokens before reset
            // The reset below discards the audio a split character could
            // continue into, so nothing may be held back here.
            let stall_rescued = self.hypothesis_buffer.flush_all();
            self.emit_committed(stall_rescued, false, &mut new_segments);
            self.audio_buffer.trim_before(current_offset);
            self.hypothesis_buffer.reset_with_time(current_offset);
            if let Some(ref mut policy) = self.policy {
                policy.reset();
            }
            self.last_commit_time = current_offset;
        }

        // Buffer trimming — may flush tentative tokens before discarding them
        let trim_segments = self.trim_buffer_if_needed()?;
        if !trim_segments.is_empty() {
            new_segments.extend(trim_segments);
            // Recompute tentative after trim flushed tokens
            let tentative = self.hypothesis_buffer.get_tentative();
            let tentative_ids: Vec<u32> = tentative.iter().map(|t| t.token_id).collect();
            tentative_text = self
                .tokenizer
                .decode(&tentative_ids, true)
                .unwrap_or_default();
        }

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

        // Flush all remaining tokens from hypothesis buffer
        let remaining = self.hypothesis_buffer.flush_all();
        let mut final_segments = Vec::new();
        self.emit_committed(remaining, false, &mut final_segments);

        let current_offset = self.current_time_offset();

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
        self.committed.clear();
        self.context_tokens.clear();
        self.language_token = None;
        self.last_commit_time = 0.0;
        self.post_trim_guard_rounds = 0;
        self.segment_decoder.clear();
        Ok(())
    }

    /// Reset the session while preserving the detected language token.
    /// Used when the real-time pipeline drops backlogged audio and starts
    /// a fresh segment: re-detecting the language would add an extra
    /// encoder/decoder pass exactly when inference is already behind, and
    /// the language does not change mid-utterance.
    pub fn reset_keep_language(&mut self) -> Result<()> {
        self.audio_buffer.reset();
        self.hypothesis_buffer.reset();
        if let Some(ref mut policy) = self.policy {
            policy.reset();
        }
        self.committed.clear();
        self.context_tokens.clear();
        self.last_commit_time = 0.0;
        self.post_trim_guard_rounds = 0;
        self.segment_decoder.clear();
        Ok(())
    }

    /// Advance the audio buffer's absolute time offset by `dropped_sec`.
    /// Call after `reset_keep_language()` (buffer empty) when the pipeline
    /// discarded `dropped_sec` of un-processed audio, so timestamps of the
    /// resumed segment stay aligned with wall-clock input time.
    pub fn advance_time_offset(&mut self, dropped_sec: f64) {
        self.audio_buffer.advance_time_offset(dropped_sec);
    }

    /// Absolute wall-clock time of the audio buffer's trailing edge.
    /// Equals `buffer_time_offset + duration`. Use this as the single
    /// source of truth for "where in the stream are we right now" so
    /// callers (apply_backlog_drop, telemetry, etc.) cannot drift apart.
    pub fn current_time_offset(&self) -> f64 {
        self.audio_buffer.buffer_time_offset() + self.audio_buffer.duration()
    }

    /// Internal: greedy decode with AlignAtt stop condition and repetition detection.
    /// Returns (tokens, probs, prefix_len, final_attn_weights) where prefix_len is the number of
    /// non-content prefix tokens (sot, context, lang, task, notimestamps).
    fn decode_streaming(
        &self,
        model: &mut dyn WhisperModelForStreaming,
        audio_features: &Tensor,
        content_frames: usize,
        policy: &mut dyn StreamingPolicy,
    ) -> Result<DecodeStreamingResult> {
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
            content_frames,
            content_sec,
            max_tokens_for_content,
            self.alignment_layer_indices,
        );

        let mut last_attn_weights: Vec<(usize, Tensor)> = Vec::new();

        for step in 0..max_tokens_for_content {
            let tokens_t = Tensor::new(tokens.as_slice(), &self.device)?;
            let tokens_t = tokens_t.unsqueeze(0)?;
            let flush = step == 0;

            let ys = if !self.alignment_layer_indices.is_empty() {
                let (ys, weights) = model.decoder_forward_with_cross_attn(
                    &tokens_t,
                    audio_features,
                    flush,
                    &self.alignment_layer_indices,
                )?;
                last_attn_weights = weights;
                ys
            } else {
                model.decoder_forward(&tokens_t, audio_features, flush)?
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
                    return Ok((vec![], vec![], 0, Vec::new()));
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
            if !last_attn_weights.is_empty()
                && policy.should_stop(&last_attn_weights, &tokens, content_frames)?
            {
                tracing::debug!(
                    "AlignAtt should_stop=true at step {}, content_frames={}",
                    step,
                    content_frames,
                );
                break;
            }

            // Skip softmax when confidence is not used (threshold <= 0.0)
            let prob = if self.config.confidence_threshold > 0.0 {
                softmax(&logits, candle_core::D::Minus1)?
                    .i(next_token as usize)?
                    .to_scalar::<f32>()?
            } else {
                0.0
            };

            tokens.push(next_token);
            probs.push(prob);

            // Repetition detection: check if the last N tokens form a repeating pattern
            let decoded_tokens = &tokens[prefix_len..];
            if decoded_tokens.len() >= 6
                && let Some(repeat_len) = detect_repetition(decoded_tokens, 3)
            {
                // Truncate to keep only the first occurrence of the repeated pattern
                let keep = prefix_len + (decoded_tokens.len() - repeat_len * 2);
                tracing::debug!(
                    "Repetition detected at step {}: pattern_len={}, truncating to {} tokens",
                    step,
                    repeat_len,
                    keep,
                );
                tokens.truncate(keep);
                probs.truncate(keep);
                break;
            }

            if tokens.len() > model.config().max_target_positions {
                break;
            }
        }

        Ok((tokens, probs, prefix_len, last_attn_weights))
    }

    /// Build a no-op streaming output with only tentative text (no new confirmed segments).
    fn build_tentative_output(&self) -> StreamingOutput {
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
        let current_offset = self.current_time_offset();
        StreamingOutput {
            new_confirmed_segments: Vec::new(),
            tentative_text,
            current_offset,
            is_final: false,
        }
    }

    /// Remove old committed tokens that are no longer referenced by
    /// build_prompt() (200-char window) or strip_committed_overlap (tail 50 tokens).
    fn trim_old_committed(&mut self) {
        // Keep enough tokens for: prompt building + overlap detection margin
        const OVERLAP_MARGIN: usize = 60; // strip_committed_overlap searches up to 50
        let keep_min = self.max_context_tokens + OVERLAP_MARGIN;
        if self.committed.len() <= keep_min {
            return;
        }
        let drain_count = self.committed.len() - keep_min;
        self.committed.drain(..drain_count);
    }

    /// Find a trim point at a sentence boundary (Python's chunk_completed_sentence equivalent).
    /// Returns the end time of the penultimate sentence if 2+ sentences exist in the buffer.
    fn find_sentence_trim_point(&self) -> Option<f64> {
        let offset = self.audio_buffer.buffer_time_offset();
        let in_buffer: Vec<&StreamingToken> =
            self.committed.iter().filter(|t| t.end > offset).collect();
        if in_buffer.is_empty() {
            return None;
        }

        let sentence_ends: &[char] = &['。', '！', '？', '!', '?', '.'];
        let mut sentences: Vec<f64> = Vec::new();
        for token in &in_buffer {
            let text = token.text.trim();
            if text
                .chars()
                .last()
                .is_some_and(|c| sentence_ends.contains(&c))
            {
                sentences.push(token.end);
            }
        }

        tracing::debug!(
            "find_sentence_trim_point: in_buffer={}, sentences_found={}, sentence_ends={:?}",
            in_buffer.len(),
            sentences.len(),
            sentences,
        );

        // Python: chunk at penultimate sentence end (keep last sentence + tentative in buffer).
        // With 1 sentence: trim at that sentence end (everything before it leaves the buffer).
        if sentences.len() >= 2 {
            Some(sentences[sentences.len() - 2])
        } else if sentences.len() == 1 {
            Some(sentences[0])
        } else {
            None
        }
    }

    fn trim_buffer_if_needed(&mut self) -> Result<Vec<StreamingSegment>> {
        if self.audio_buffer.duration() <= self.config.buffer_trimming_sec {
            return Ok(Vec::new());
        }

        let offset = self.audio_buffer.buffer_time_offset();

        // Prefer sentence-boundary trim (Python-compatible)
        let sentence_trim = self.find_sentence_trim_point();
        let trim_to = sentence_trim.unwrap_or_else(|| {
            // Fallback: existing min_keep logic
            let min_keep = 10;
            if self.committed.is_empty() {
                self.mechanical_trim_point()
            } else {
                let in_buffer: Vec<&StreamingToken> =
                    self.committed.iter().filter(|t| t.end > offset).collect();
                if in_buffer.len() > min_keep {
                    in_buffer[in_buffer.len() - min_keep].end
                } else if let Some(last) = self.committed.last() {
                    if last.end > offset {
                        last.end
                    } else {
                        self.mechanical_trim_point()
                    }
                } else {
                    self.mechanical_trim_point()
                }
            }
        });

        self.hypothesis_buffer.trim_committed_before(trim_to);
        self.hypothesis_buffer.trim_tentative_before(trim_to);
        self.audio_buffer.trim_before(trim_to);
        if let Some(ref mut policy) = self.policy {
            policy.reset();
        }
        self.post_trim_guard_rounds = 5;
        tracing::debug!(
            "Buffer trimmed: new offset={:.2}s, remaining duration={:.2}s, context_tokens={}, used_sentence_boundary={}",
            self.audio_buffer.buffer_time_offset(),
            self.audio_buffer.duration(),
            self.context_tokens.len(),
            sentence_trim.is_some(),
        );
        Ok(Vec::new())
    }

    /// Single path for turning newly committed tokens into confirmed
    /// segments, so that every emitter (regular commit, stall rescue,
    /// finish) gets the same overlap removal and U+FFFD handling.
    /// `hold_incomplete` keeps a trailing split character for the next call;
    /// pass false when no continuation can follow. Returns whether any token
    /// survived overlap removal.
    fn emit_committed(
        &mut self,
        tokens: Vec<StreamingToken>,
        hold_incomplete: bool,
        out: &mut Vec<StreamingSegment>,
    ) -> bool {
        let tokens =
            dedup_against_committed_impl(&self.committed, &mut self.post_trim_guard_rounds, tokens);
        let has_tokens = !tokens.is_empty();
        // Accumulate committed tokens externally (Python's self.committed.extend)
        self.committed.extend_from_slice(&tokens);
        self.trim_old_committed();

        let decode = |ids: &[u32]| self.tokenizer.decode(ids, true).unwrap_or_default();
        let segment = if hold_incomplete {
            self.segment_decoder.commit(tokens, decode)
        } else {
            self.segment_decoder.commit_final(tokens, decode)
        };
        out.extend(segment);
        has_tokens
    }

    fn mechanical_trim_point(&self) -> f64 {
        let keep = match self.config.buffer_trimming_mode {
            BufferTrimmingMode::Segment => self.config.min_chunk_sec,
            BufferTrimmingMode::Sentence => self.config.min_chunk_sec * 2.0,
        };
        self.current_time_offset() - keep
    }
}

/// Remove tokens in `new_committed` that re-state already committed text.
/// Every path that emits confirmed segments must go through this so that
/// re-decoded audio (after trim or stall) is not reported twice.
fn dedup_against_committed_impl(
    committed: &[StreamingToken],
    post_trim_guard_rounds: &mut u32,
    new_committed: Vec<StreamingToken>,
) -> Vec<StreamingToken> {
    let new_committed = strip_committed_overlap_impl(committed, new_committed);
    if *post_trim_guard_rounds > 0 && !new_committed.is_empty() {
        *post_trim_guard_rounds -= 1;
        strip_post_trim_overlap_impl(committed, new_committed)
    } else {
        new_committed
    }
}

/// Aggressive overlap detection used only immediately after buffer trim.
/// Checks if committed tail text is a prefix of (or contained in) the new committed text.
fn strip_post_trim_overlap_impl(
    committed: &[StreamingToken],
    new_committed: Vec<StreamingToken>,
) -> Vec<StreamingToken> {
    if new_committed.is_empty() || committed.is_empty() {
        return new_committed;
    }

    let tail_count = committed.len().min(20);
    let committed_tail_text: String = committed[committed.len() - tail_count..]
        .iter()
        .map(|t| t.text.replace('\u{FFFD}', ""))
        .collect();

    let head_count = new_committed.len().min(30);
    let new_text: String = new_committed[..head_count]
        .iter()
        .map(|t| t.text.replace('\u{FFFD}', ""))
        .collect();

    if committed_tail_text.is_empty() || new_text.is_empty() {
        return new_committed;
    }

    // Check if committed tail text appears as a prefix of new text
    if !new_text.starts_with(&committed_tail_text) {
        // Also check if a substantial suffix of committed_tail is a prefix of new_text.
        // Lower threshold than general containment since this runs only after trim.
        let committed_chars: Vec<char> = committed_tail_text.chars().collect();
        const MIN_OVERLAP: usize = 3;
        let mut best_suffix_len = 0usize;
        for start in 0..committed_chars.len().saturating_sub(MIN_OVERLAP) {
            let suffix: String = committed_chars[start..].iter().collect();
            if new_text.starts_with(&suffix) && suffix.chars().count() >= MIN_OVERLAP {
                best_suffix_len = suffix.chars().count();
                break;
            }
        }

        if best_suffix_len == 0 {
            // Reverse check: if entire new_text is contained in committed_tail_text,
            // all new tokens are duplicates (post-trim re-decode of already committed text)
            if new_text.chars().count() >= MIN_OVERLAP && committed_tail_text.contains(&new_text) {
                tracing::debug!(
                    "strip_post_trim_overlap: removing all {} tokens (new_text contained in committed)",
                    new_committed.len(),
                );
                return Vec::new();
            }
            return new_committed;
        }

        // Count tokens to strip
        let mut chars_covered = 0usize;
        let mut tokens_to_strip = 0usize;
        for token in new_committed.iter().take(head_count) {
            let token_text = token.text.replace('\u{FFFD}', "");
            let token_chars = token_text.chars().count();
            if chars_covered + token_chars <= best_suffix_len {
                chars_covered += token_chars;
                tokens_to_strip += 1;
            } else {
                break;
            }
        }

        if tokens_to_strip > 0 {
            tracing::debug!(
                "strip_post_trim_overlap: removing {} tokens (suffix-prefix, {} chars)",
                tokens_to_strip,
                best_suffix_len,
            );
            return new_committed[tokens_to_strip..].to_vec();
        }
        return new_committed;
    }

    // committed tail is a full prefix of new text
    let overlap_chars = committed_tail_text.chars().count();
    let mut chars_covered = 0usize;
    let mut tokens_to_strip = 0usize;
    for token in new_committed.iter().take(head_count) {
        let token_text = token.text.replace('\u{FFFD}', "");
        let token_chars = token_text.chars().count();
        if chars_covered + token_chars <= overlap_chars {
            chars_covered += token_chars;
            tokens_to_strip += 1;
        } else {
            break;
        }
    }

    if tokens_to_strip > 0 {
        tracing::debug!(
            "strip_post_trim_overlap: removing {} tokens (full prefix, {} chars)",
            tokens_to_strip,
            overlap_chars,
        );
        new_committed[tokens_to_strip..].to_vec()
    } else {
        new_committed
    }
}

/// Strip overlap between committed and new_committed by finding the longest
/// suffix of `committed` that matches a prefix of `new_committed` (text-based).
/// No upper bound on n-gram size so it catches 20+ token duplicates after trim.
fn strip_committed_overlap_impl(
    committed: &[StreamingToken],
    new_committed: Vec<StreamingToken>,
) -> Vec<StreamingToken> {
    if new_committed.is_empty() || committed.is_empty() {
        return new_committed;
    }
    let cn = committed.len();
    let nn = new_committed.len();
    let max_ngram = cn.min(nn);
    let mut strip_count = 0;
    for i in 1..=max_ngram {
        let committed_tail: Vec<String> = committed[cn - i..]
            .iter()
            .map(|t| t.text.replace('\u{FFFD}', ""))
            .collect();
        let new_head: Vec<String> = new_committed[..i]
            .iter()
            .map(|t| t.text.replace('\u{FFFD}', ""))
            .collect();
        if committed_tail == new_head {
            strip_count = i;
        }
    }
    if strip_count > 0 {
        tracing::debug!(
            "strip_committed_overlap: removing {} overlapping tokens (token-level)",
            strip_count,
        );
        return new_committed[strip_count..].to_vec();
    }

    // Anchor search: detect overlap when new_committed re-produces tokens
    // from the middle of committed (happens after buffer trim).
    let anchor_len = nn.clamp(1, 3);
    let anchor_texts: Vec<String> = new_committed[..anchor_len]
        .iter()
        .map(|t| t.text.replace('\u{FFFD}', ""))
        .collect();

    // Skip anchor search if all anchor tokens are pure digits/punctuation
    // (e.g. "0120", "55") — these are too common and cause false-positive matches
    let all_numeric = anchor_texts.iter().all(|t| {
        t.chars()
            .all(|c| c.is_ascii_digit() || c.is_ascii_punctuation() || c == '-' || c == '.')
    });

    if !all_numeric {
        let search_limit = cn.min(50);
        for start in (cn.saturating_sub(search_limit)..cn).rev() {
            if start + anchor_len > cn {
                continue;
            }
            let candidate: Vec<String> = committed[start..start + anchor_len]
                .iter()
                .map(|t| t.text.replace('\u{FFFD}', ""))
                .collect();
            if candidate == anchor_texts {
                let match_len = committed[start..]
                    .iter()
                    .zip(new_committed.iter())
                    .take_while(|(c, n)| {
                        c.text.replace('\u{FFFD}', "") == n.text.replace('\u{FFFD}', "")
                    })
                    .count();
                let remaining_committed = cn - start;
                // Only strip if match covers all remaining committed tokens from anchor
                // (prevents mid-committed false positives that cause text loss)
                if match_len >= 2 && match_len >= remaining_committed {
                    tracing::debug!(
                        "strip_committed_overlap: removing {} tokens via anchor search at committed[{}]",
                        match_len,
                        start,
                    );
                    return new_committed[match_len..].to_vec();
                }
            }
        }
    }

    // Text-level fallback: when token boundaries differ but text overlaps.
    // e.g. committed ends with "保ちます。" (1 token), new starts with "ちます" (1 token)
    // Token-level comparison misses this, but text suffix-prefix matching catches it.
    let text_strip = text_suffix_prefix_overlap(committed, &new_committed);
    if text_strip > 0 {
        tracing::debug!(
            "strip_committed_overlap: removing {} overlapping tokens (text-level fallback)",
            text_strip,
        );
        return new_committed[text_strip..].to_vec();
    }

    // Substring containment fallback: detect when committed tail text contains
    // new head text as a substring (not just suffix-prefix). This catches cases
    // where trim causes re-generation of mid-committed phrases.
    let contain_strip = text_containment_overlap(committed, &new_committed);
    if contain_strip > 0 {
        tracing::debug!(
            "strip_committed_overlap: removing {} overlapping tokens (containment fallback)",
            contain_strip,
        );
        return new_committed[contain_strip..].to_vec();
    }

    new_committed
}

/// Find the number of leading tokens in `new_committed` whose text is fully
/// covered by a suffix-prefix overlap between the concatenated text of
/// `committed` tail and `new_committed` head.
///
/// Only removes tokens that are *fully* covered by the overlap (safe side).
fn text_suffix_prefix_overlap(
    committed: &[StreamingToken],
    new_committed: &[StreamingToken],
) -> usize {
    if committed.is_empty() || new_committed.is_empty() {
        return 0;
    }

    // Use up to 20 tokens from each side to build comparison strings
    let tail_count = committed.len().min(20);
    let head_count = new_committed.len().min(20);

    let committed_text: String = committed[committed.len() - tail_count..]
        .iter()
        .map(|t| t.text.replace('\u{FFFD}', ""))
        .collect();
    let new_text: String = new_committed[..head_count]
        .iter()
        .map(|t| t.text.replace('\u{FFFD}', ""))
        .collect();

    // Find longest suffix of committed_text that equals a prefix of new_text
    let overlap_chars = longest_suffix_prefix_match(&committed_text, &new_text);
    // Retry without trailing punctuation when strict match fails
    let overlap_chars = if overlap_chars == 0 {
        let trimmed = strip_trailing_punctuation(&committed_text);
        if trimmed.chars().count() < committed_text.chars().count() {
            longest_suffix_prefix_match(trimmed, &new_text)
        } else {
            0
        }
    } else {
        overlap_chars
    };
    if overlap_chars == 0 {
        return 0;
    }

    // Count how many leading tokens of new_committed are fully covered
    let mut chars_covered = 0usize;
    let mut tokens_to_strip = 0usize;
    for token in new_committed.iter().take(head_count) {
        let token_chars = token.text.chars().count();
        if chars_covered + token_chars <= overlap_chars {
            chars_covered += token_chars;
            tokens_to_strip += 1;
        } else {
            // Partial coverage — stop here (safe side: don't remove partial tokens)
            break;
        }
    }

    tokens_to_strip
}

/// Detect when committed tail text *contains* a substring that matches a prefix
/// of new_committed text. This catches post-trim re-generation where the decoder
/// reproduces a phrase from the middle of committed (not just suffix-prefix overlap).
///
/// Example: committed_text = "...お肌のことでお悩みの方は、ぜひ一度"
///          new_text = "のことでお悩みの方は、ぜひ一度、無添加..."
///          → "のことでお悩みの方は、ぜひ一度" is contained in committed tail
fn text_containment_overlap(
    committed: &[StreamingToken],
    new_committed: &[StreamingToken],
) -> usize {
    if committed.is_empty() || new_committed.is_empty() {
        return 0;
    }

    let tail_count = committed.len().min(30);
    let head_count = new_committed.len().min(20);

    let committed_text: String = committed[committed.len() - tail_count..]
        .iter()
        .map(|t| t.text.replace('\u{FFFD}', ""))
        .collect();
    let new_text: String = new_committed[..head_count]
        .iter()
        .map(|t| t.text.replace('\u{FFFD}', ""))
        .collect();

    if committed_text.is_empty() || new_text.is_empty() {
        return 0;
    }

    // Find the longest prefix of new_text that is a substring of committed_text,
    // but NOT starting at position 0 of committed_text (to avoid false positives
    // when new content simply re-starts the same text with different endings).
    let committed_chars: Vec<char> = committed_text.chars().collect();
    let new_chars: Vec<char> = new_text.chars().collect();

    // Minimum overlap length to prevent false positives
    const MIN_OVERLAP_CHARS: usize = 6;

    let mut best_overlap_chars = 0usize;
    let max_check = committed_chars.len().min(new_chars.len());
    for len in (MIN_OVERLAP_CHARS..=max_check).rev() {
        let prefix: String = new_chars[..len].iter().collect();
        if let Some(pos) = committed_text.find(&prefix) {
            // Reject if match starts at the very beginning of committed text,
            // as this is likely a full re-decode rather than mid-phrase overlap
            if pos > 0 {
                best_overlap_chars = len;
                break;
            }
        }
    }

    if best_overlap_chars == 0 {
        return 0;
    }

    // Count how many leading tokens of new_committed are fully covered
    let mut chars_covered = 0usize;
    let mut tokens_to_strip = 0usize;
    for token in new_committed.iter().take(head_count) {
        let token_text = token.text.replace('\u{FFFD}', "");
        let token_chars = token_text.chars().count();
        if chars_covered + token_chars <= best_overlap_chars {
            chars_covered += token_chars;
            tokens_to_strip += 1;
        } else {
            break;
        }
    }

    tokens_to_strip
}

const SENTENCE_END_PUNCTUATION: &[char] = &['。', '！', '？', '!', '?', '…', '、', '.'];

fn strip_trailing_punctuation(s: &str) -> &str {
    s.trim_end_matches(SENTENCE_END_PUNCTUATION)
}

/// Find the length (in chars) of the longest string that is both a suffix of
/// `a` and a prefix of `b`.
fn longest_suffix_prefix_match(a: &str, b: &str) -> usize {
    let a_chars: Vec<char> = a.chars().collect();
    let b_chars: Vec<char> = b.chars().collect();
    let max_len = a_chars.len().min(b_chars.len());

    let mut best = 0;
    for len in 1..=max_len {
        let a_suffix = &a_chars[a_chars.len() - len..];
        let b_prefix = &b_chars[..len];
        if a_suffix == b_prefix {
            best = len;
        }
    }
    best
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

#[cfg(test)]
mod tests {
    use super::*;

    fn tok(id: u32, text: &str) -> StreamingToken {
        StreamingToken {
            token_id: id,
            text: text.to_string(),
            confidence: 0.9,
            start: 0.0,
            end: 0.0,
        }
    }

    #[test]
    fn test_strip_committed_overlap_large_overlap() {
        // 20+ token overlap should be detected now that max_ngram cap is removed
        let committed: Vec<StreamingToken> = (0..30).map(|i| tok(i, &format!("w{}", i))).collect();
        // new_committed starts with committed[10..30] (20 tokens overlap) + 5 new
        let mut new_committed: Vec<StreamingToken> =
            (10..30).map(|i| tok(i, &format!("w{}", i))).collect();
        new_committed.extend((100..105).map(|i| tok(i, &format!("n{}", i))));

        let result = strip_committed_overlap_impl(&committed, new_committed);
        assert_eq!(result.len(), 5, "expected only 5 new tokens: {:?}", result);
        assert_eq!(result[0].text, "n100");
        assert_eq!(result[4].text, "n104");
    }

    #[test]
    fn test_strip_committed_overlap_no_overlap() {
        let committed = vec![tok(1, "A"), tok(2, "B")];
        let new_committed = vec![tok(3, "C"), tok(4, "D")];
        let result = strip_committed_overlap_impl(&committed, new_committed.clone());
        assert_eq!(result.len(), 2);
        assert_eq!(result[0].text, "C");
    }

    #[test]
    fn test_strip_committed_overlap_partial() {
        let committed = vec![tok(1, "A"), tok(2, "B"), tok(3, "C")];
        let new_committed = vec![tok(2, "B"), tok(3, "C"), tok(4, "D"), tok(5, "E")];
        let result = strip_committed_overlap_impl(&committed, new_committed);
        assert_eq!(result.len(), 2);
        assert_eq!(result[0].text, "D");
        assert_eq!(result[1].text, "E");
    }

    #[test]
    fn test_strip_committed_overlap_empty() {
        let result = strip_committed_overlap_impl(&[], vec![tok(1, "A")]);
        assert_eq!(result.len(), 1);
        let result = strip_committed_overlap_impl(&[tok(1, "A")], vec![]);
        assert!(result.is_empty());
    }

    #[test]
    fn test_detect_repetition_basic() {
        // [1, 2, 1, 2, 1, 2] → pattern [1,2] repeats 3 times
        assert_eq!(detect_repetition(&[1, 2, 1, 2, 1, 2], 3), Some(2));
        // No repetition
        assert_eq!(detect_repetition(&[1, 2, 3, 4, 5, 6], 3), None);
    }

    #[test]
    fn test_strip_committed_overlap_text_level_fallback() {
        // Token boundaries differ but text overlaps:
        // committed ends with "保ちます" (1 token), new starts with "ちます" (1 token)
        // suffix-prefix: "保ちます" suffix "ちます" matches "ちます" prefix "ちます"
        let committed = vec![tok(1, "健やかに"), tok(2, "保ちます")];
        let new_committed = vec![
            tok(3, "ちます"),
            tok(4, "お肌のことで"),
            tok(5, "お悩みの方は"),
        ];
        let result = strip_committed_overlap_impl(&committed, new_committed);
        assert_eq!(
            result.len(),
            2,
            "expected 2 tokens after text-level dedup: {:?}",
            result
        );
        assert_eq!(result[0].text, "お肌のことで");
        assert_eq!(result[1].text, "お悩みの方は");
    }

    #[test]
    fn test_strip_committed_overlap_text_level_multi_token() {
        // Overlap spans multiple new tokens
        // committed: "...ABCdef"  new: "CD", "ef", "GH"
        // suffix-prefix match: "Cdef" doesn't work because tokens are "CD"+"ef"
        // Actually: committed_text="ABCdef", new_text="CDefGH"
        // suffix-prefix match of "ABCdef" and "CDefGH" → no match (case differs)
        // Let's use a cleaner example:
        let committed = vec![tok(1, "abcdef")];
        let new_committed = vec![tok(2, "def"), tok(3, "ghi"), tok(4, "jkl")];
        let result = strip_committed_overlap_impl(&committed, new_committed);
        assert_eq!(result.len(), 2, "expected 2 tokens: {:?}", result);
        assert_eq!(result[0].text, "ghi");
        assert_eq!(result[1].text, "jkl");
    }

    #[test]
    fn test_strip_committed_overlap_text_level_partial_token_safe() {
        // Overlap covers only part of a token — should NOT strip it (safe side)
        let committed = vec![tok(1, "abcde")];
        let new_committed = vec![tok(2, "defgh"), tok(3, "ijk")];
        // suffix-prefix match: "de" (2 chars), but "defgh" is 5 chars → partial → no strip
        let result = strip_committed_overlap_impl(&committed, new_committed);
        assert_eq!(
            result.len(),
            2,
            "partial token should not be stripped: {:?}",
            result
        );
        assert_eq!(result[0].text, "defgh");
    }

    #[test]
    fn test_strip_committed_overlap_text_level_no_overlap() {
        let committed = vec![tok(1, "abc")];
        let new_committed = vec![tok(2, "xyz"), tok(3, "uvw")];
        let result = strip_committed_overlap_impl(&committed, new_committed);
        assert_eq!(result.len(), 2);
        assert_eq!(result[0].text, "xyz");
    }

    #[test]
    fn test_longest_suffix_prefix_match_basic() {
        assert_eq!(longest_suffix_prefix_match("abcdef", "defghi"), 3);
        assert_eq!(longest_suffix_prefix_match("abc", "xyz"), 0);
        assert_eq!(longest_suffix_prefix_match("abc", "abc"), 3);
        assert_eq!(longest_suffix_prefix_match("保ちます", "ちますお肌"), 3);
        assert_eq!(longest_suffix_prefix_match("保ちます。", "ます。お肌"), 3);
        // No match when punctuation breaks suffix alignment
        assert_eq!(longest_suffix_prefix_match("保ちます。", "ちますお肌"), 0);
    }

    #[test]
    fn test_strip_trailing_punctuation() {
        assert_eq!(strip_trailing_punctuation("保ちます。"), "保ちます");
        assert_eq!(strip_trailing_punctuation("終わり。！"), "終わり");
        assert_eq!(strip_trailing_punctuation("hello!"), "hello");
        assert_eq!(strip_trailing_punctuation("no punct"), "no punct");
        assert_eq!(strip_trailing_punctuation(""), "");
    }

    #[test]
    fn test_text_suffix_prefix_overlap_with_punctuation() {
        // "保ちます。" + "ちます..." → should detect "ちます" overlap after stripping "。"
        let committed = vec![tok(1, "健やかに"), tok(2, "保ちます"), tok(3, "。")];
        let new_committed = vec![
            tok(4, "ちます"),
            tok(5, "お肌のことで"),
            tok(6, "お悩みの方は"),
        ];
        let result = strip_committed_overlap_impl(&committed, new_committed);
        assert_eq!(
            result.len(),
            2,
            "punctuation-aware dedup should remove 'ちます': {:?}",
            result
        );
        assert_eq!(result[0].text, "お肌のことで");
        assert_eq!(result[1].text, "お悩みの方は");
    }

    #[test]
    fn test_text_suffix_prefix_overlap_punctuation_itself_overlaps() {
        // Punctuation is part of the overlap — strict match should handle it
        let committed = vec![tok(1, "abc"), tok(2, "。")];
        let new_committed = vec![tok(3, "。"), tok(4, "def")];
        let result = strip_committed_overlap_impl(&committed, new_committed);
        assert_eq!(
            result.len(),
            1,
            "punctuation overlap via strict match: {:?}",
            result
        );
        assert_eq!(result[0].text, "def");
    }

    #[test]
    fn test_text_suffix_prefix_overlap_multiple_trailing_punctuation() {
        // "終わり。！" + "わり..." → strip "。！" then match "わり"
        let committed = vec![tok(1, "終わり。！")];
        let new_committed = vec![tok(2, "わり"), tok(3, "次の文")];
        let result = strip_committed_overlap_impl(&committed, new_committed);
        assert_eq!(
            result.len(),
            1,
            "multi-punctuation strip should detect overlap: {:?}",
            result
        );
        assert_eq!(result[0].text, "次の文");
    }

    #[test]
    fn test_anchor_search_mid_overlap() {
        // Simulates post-trim scenario: committed has [..., "一度"], new_committed
        // starts with tokens from the middle of committed.
        let committed = vec![
            tok(1, "お肌のことで"),
            tok(2, "お悩みの方は"),
            tok(3, "ぜひ"),
            tok(4, "一度"),
        ];
        let new_committed = vec![
            tok(1, "お肌のことで"),
            tok(2, "お悩みの方は"),
            tok(5, "ぜひ"),
            tok(6, "一度"),
            tok(7, "お試しください"),
        ];
        let result = strip_committed_overlap_impl(&committed, new_committed);
        assert_eq!(
            result.len(),
            1,
            "anchor search should remove 4 overlapping tokens: {:?}",
            result
        );
        assert_eq!(result[0].text, "お試しください");
    }

    #[test]
    fn test_anchor_search_no_false_positive() {
        // Single token match should not trigger anchor search (match_len < 2)
        let committed = vec![tok(1, "です"), tok(2, "が")];
        let new_committed = vec![tok(3, "です"), tok(4, "ので"), tok(5, "注意")];
        let result = strip_committed_overlap_impl(&committed, new_committed);
        // "です" matches at committed[0], but then "が" != "ので" → match_len=1 < 2
        // suffix-prefix: committed[-1:]="が" vs new[0]="です" → no match
        // Should return all tokens unchanged
        assert_eq!(
            result.len(),
            3,
            "single-token anchor should not cause false positive: {:?}",
            result
        );
    }

    #[test]
    fn test_anchor_search_mid_committed_no_strip() {
        // Anchor matches in the middle of committed but does NOT reach the end.
        // Should NOT strip — prevents text loss when decoder shifts token boundaries.
        let committed = vec![
            tok(1, "お肌のことで"),
            tok(2, "お悩みの方は"),
            tok(3, "ぜひ"),
            tok(4, "一度"),
            tok(5, "お試しください"),
        ];
        // new_committed starts with tokens matching committed[0..2] but committed
        // has more tokens after that — mid-committed match should be rejected.
        let new_committed = vec![
            tok(1, "お肌のことで"),
            tok(2, "お悩みの方は"),
            tok(6, "ぜひ一度"),
            tok(7, "お電話ください"),
        ];
        let result = strip_committed_overlap_impl(&committed, new_committed);
        // match at committed[0] with match_len=2, but remaining_committed=5 > 2 → skip
        // text-level fallback may or may not match; the key is no over-stripping
        assert!(
            result.len() >= 2,
            "mid-committed anchor should not over-strip: {:?}",
            result
        );
        // "お悩みの方は" should not be lost
        let all_text: String = result.iter().map(|t| t.text.as_str()).collect();
        assert!(
            all_text.contains("お電話ください"),
            "final text should be preserved: {}",
            all_text
        );
    }

    #[test]
    fn test_anchor_search_numeric_skip() {
        // Numeric tokens like "0120", "55" should not trigger anchor search
        let committed = vec![
            tok(1, "お電話"),
            tok(2, "0120"),
            tok(3, "-"),
            tok(4, "55"),
            tok(5, "-"),
            tok(6, "95"),
        ];
        let new_committed = vec![
            tok(7, "0120"),
            tok(8, "55"),
            tok(9, "-"),
            tok(10, "95"),
            tok(11, "まで"),
        ];
        let result = strip_committed_overlap_impl(&committed, new_committed);
        // Without numeric skip, anchor would match "0120" at committed[1] and strip.
        // With numeric skip, falls through to text-level or returns unchanged.
        let all_text: String = result.iter().map(|t| t.text.as_str()).collect();
        assert!(
            all_text.contains("まで"),
            "final token should be preserved: {}",
            all_text
        );
    }

    #[test]
    fn test_ufffd_token_level_overlap() {
        // U+FFFD in token text should be ignored during comparison
        let committed = vec![tok(1, "お"), tok(2, "肌")];
        let new_committed = vec![tok(1, "\u{FFFD}お"), tok(2, "肌"), tok(3, "のことで")];
        let result = strip_committed_overlap_impl(&committed, new_committed);
        assert_eq!(result.len(), 1, "U+FFFD should be ignored: {:?}", result);
        assert_eq!(result[0].text, "のことで");
    }

    #[test]
    fn test_ufffd_text_level_overlap() {
        // U+FFFD in text-level overlap detection
        // After FFFD removal: committed="保ちます", new="ちます" + "お肌"
        // suffix-prefix match: "ちます" (3 chars) overlaps
        // Token "ちます" has 3 chars (no FFFD), fully covered → stripped
        let committed = vec![tok(1, "保ちます")];
        let new_committed = vec![tok(2, "ちます"), tok(3, "お肌")];
        let result = strip_committed_overlap_impl(&committed, new_committed);
        assert_eq!(result.len(), 1, "text-level fallback: {:?}", result);
        assert_eq!(result[0].text, "お肌");
    }

    #[test]
    fn test_ufffd_text_level_overlap_with_replacement_char() {
        // Token with FFFD: "\u{FFFD}ちます" → after removal "ちます" (3 chars)
        // committed_text (after FFFD removal) = "保ちます"
        // new_text (after FFFD removal) = "ちますお肌"
        // suffix-prefix: "ちます" (3 chars) → overlap_chars=3
        // But token "\u{FFFD}ちます" has 4 chars, only 3 covered → partial, safe side: no strip
        // This is correct behavior — FFFD tokens are inherently problematic
        let committed = vec![tok(1, "保ちます")];
        let new_committed = vec![tok(2, "\u{FFFD}ちます"), tok(3, "お肌")];
        let result = strip_committed_overlap_impl(&committed, new_committed);
        // The FFFD token can't be fully covered (4 chars > 3 overlap), so no strip
        assert_eq!(
            result.len(),
            2,
            "partial FFFD token not stripped (safe): {:?}",
            result
        );
    }

    // --- text_containment_overlap tests ---

    #[test]
    fn test_text_containment_overlap_basic() {
        // committed tail contains new head as substring
        let committed = vec![
            tok(1, "お肌のことで"),
            tok(2, "お悩みの方は"),
            tok(3, "、"),
            tok(4, "ぜひ一度"),
        ];
        let new_committed = vec![
            tok(5, "のことで"),
            tok(6, "お悩みの方は"),
            tok(7, "、"),
            tok(8, "ぜひ一度"),
            tok(9, "、無添加"),
        ];
        let result = text_containment_overlap(&committed, &new_committed);
        // "のことでお悩みの方は、ぜひ一度" (14 chars) is contained in committed text
        assert!(
            result >= 4,
            "should strip overlapping tokens: got {}",
            result
        );
    }

    #[test]
    fn test_text_containment_overlap_no_overlap() {
        let committed = vec![tok(1, "こんにちは"), tok(2, "世界")];
        let new_committed = vec![tok(3, "さようなら"), tok(4, "また")];
        let result = text_containment_overlap(&committed, &new_committed);
        assert_eq!(result, 0);
    }

    #[test]
    fn test_text_containment_overlap_too_short() {
        // Overlap shorter than MIN_OVERLAP_CHARS (6) should not match
        let committed = vec![tok(1, "abcdefgh")];
        let new_committed = vec![tok(2, "defg"), tok(3, "xyz")];
        // "defg" is only 4 chars — below MIN_OVERLAP_CHARS
        let result = text_containment_overlap(&committed, &new_committed);
        assert_eq!(result, 0, "short overlap should be rejected");
    }

    #[test]
    fn test_text_containment_overlap_exact_min() {
        // Exactly 6 chars should match
        let committed = vec![tok(1, "あいうえおかきくけこ")];
        let new_committed = vec![tok(2, "おかきくけこ"), tok(3, "さしす")];
        let result = text_containment_overlap(&committed, &new_committed);
        assert_eq!(result, 1, "6-char overlap should match: got {}", result);
    }

    #[test]
    fn test_text_containment_overlap_empty() {
        assert_eq!(text_containment_overlap(&[], &[tok(1, "a")]), 0);
        assert_eq!(text_containment_overlap(&[tok(1, "a")], &[]), 0);
    }

    // --- find_sentence_trim_point tests (via helper) ---

    fn tok_timed(id: u32, text: &str, start: f64, end: f64) -> StreamingToken {
        StreamingToken {
            token_id: id,
            text: text.to_string(),
            confidence: 0.9,
            start,
            end,
        }
    }

    #[test]
    fn test_find_sentence_trim_point_logic() {
        // Simulate what find_sentence_trim_point does by testing the sentence detection logic
        let sentence_ends: &[char] = &['。', '！', '？', '!', '?', '.'];

        let tokens = vec![
            tok_timed(1, "こんにちは", 0.0, 1.0),
            tok_timed(2, "。", 1.0, 1.2),
            tok_timed(3, "今日は", 1.2, 2.0),
            tok_timed(4, "良い天気です", 2.0, 3.0),
            tok_timed(5, "。", 3.0, 3.2),
            tok_timed(6, "明日は", 3.2, 4.0),
        ];

        let mut sentences: Vec<f64> = Vec::new();
        for token in &tokens {
            let text = token.text.trim();
            if text
                .chars()
                .last()
                .is_some_and(|c| sentence_ends.contains(&c))
            {
                sentences.push(token.end);
            }
        }

        assert_eq!(sentences.len(), 2);
        // Penultimate sentence end
        let trim_point = sentences[sentences.len() - 2];
        assert!(
            (trim_point - 1.2).abs() < 0.01,
            "trim at first sentence end: {}",
            trim_point
        );
    }

    #[test]
    fn test_find_sentence_trim_point_single_sentence() {
        let sentence_ends: &[char] = &['。', '！', '？', '!', '?', '.'];

        let tokens = vec![
            tok_timed(1, "こんにちは", 0.0, 1.0),
            tok_timed(2, "。", 1.0, 1.2),
        ];

        let mut sentences: Vec<f64> = Vec::new();
        for token in &tokens {
            let text = token.text.trim();
            if text
                .chars()
                .last()
                .is_some_and(|c| sentence_ends.contains(&c))
            {
                sentences.push(token.end);
            }
        }

        // 1 sentence: trim at that sentence end (matches find_sentence_trim_point behavior)
        assert_eq!(sentences.len(), 1);
        let trim_point = sentences[0];
        assert!(
            (trim_point - 1.2).abs() < 0.01,
            "trim at single sentence end: {}",
            trim_point
        );
    }

    #[test]
    fn test_find_sentence_trim_point_no_punctuation() {
        let sentence_ends: &[char] = &['。', '！', '？', '!', '?', '.'];

        let tokens = vec![
            tok_timed(1, "こんにちは", 0.0, 1.0),
            tok_timed(2, "今日は", 1.0, 2.0),
        ];

        let mut sentences: Vec<f64> = Vec::new();
        for token in &tokens {
            let text = token.text.trim();
            if text
                .chars()
                .last()
                .is_some_and(|c| sentence_ends.contains(&c))
            {
                sentences.push(token.end);
            }
        }

        assert_eq!(
            sentences.len(),
            0,
            "no punctuation means no sentence boundaries"
        );
    }

    // --- strip_committed_overlap_impl containment integration ---

    #[test]
    fn test_strip_committed_overlap_containment_fallback() {
        // committed text contains the entire new head — the containment fallback should catch it
        let committed = vec![
            tok(1, "お肌のことで"),
            tok(2, "お悩みの方は"),
            tok(3, "、ぜひ一度"),
        ];
        let new_committed = vec![
            tok(4, "のことでお悩みの方は"),
            tok(5, "、ぜひ一度"),
            tok(6, "、無添加化粧品"),
        ];
        let result = strip_committed_overlap_impl(&committed, new_committed);
        // "のことでお悩みの方は、ぜひ一度" is contained in committed text
        assert!(
            result.len() <= 2,
            "containment fallback should strip overlap: {:?}",
            result
        );
        let all_text: String = result.iter().map(|t| t.text.as_str()).collect();
        assert!(
            all_text.contains("無添加化粧品"),
            "new content should be preserved: {}",
            all_text
        );
    }

    // "途" split across tokens; a stall rescue re-produces the
    // committed tail starting from the continuation token.
    fn issue16_committed() -> Vec<StreamingToken> {
        vec![
            tok(1, "\u{FFFD}"),
            tok(2, "\u{FFFD}中"),
            tok(3, "経過"),
            tok(4, "は"),
            tok(5, "判断"),
        ]
    }

    #[test]
    fn test_dedup_strips_stall_rescue_overlap() {
        let rescued = vec![
            tok(2, "\u{FFFD}中"),
            tok(3, "経過"),
            tok(4, "は"),
            tok(5, "判断"),
            tok(6, "できない"),
        ];
        let mut rounds = 0;
        let result = dedup_against_committed_impl(&issue16_committed(), &mut rounds, rescued);
        let ids: Vec<u32> = result.iter().map(|t| t.token_id).collect();
        assert_eq!(ids, vec![6]);
    }

    #[test]
    fn test_dedup_applies_post_trim_guard_and_counts_down() {
        let committed = vec![tok(1, "今日は"), tok(2, "晴れ")];
        // Token boundaries differ from committed, so only the text-level
        // post-trim guard catches the overlap.
        let new_committed = vec![tok(10, "今日"), tok(11, "は晴れ"), tok(12, "です")];
        let mut rounds = 2;
        let result = dedup_against_committed_impl(&committed, &mut rounds, new_committed);
        let ids: Vec<u32> = result.iter().map(|t| t.token_id).collect();
        assert_eq!(ids, vec![12]);
        assert_eq!(rounds, 1);
    }

    #[test]
    fn test_dedup_guard_not_consumed_by_empty_input() {
        let mut rounds = 2;
        let result = dedup_against_committed_impl(&issue16_committed(), &mut rounds, vec![]);
        assert!(result.is_empty());
        assert_eq!(rounds, 2);
    }

    #[test]
    fn test_dedup_passes_through_without_overlap() {
        let mut rounds = 0;
        let new_committed = vec![tok(6, "できない"), tok(7, "よね")];
        let result = dedup_against_committed_impl(&issue16_committed(), &mut rounds, new_committed);
        assert_eq!(result.len(), 2);
    }

    #[test]
    fn test_strip_post_trim_overlap_suffix_prefix() {
        let committed = vec![tok(1, "これは"), tok(2, "テストです")];
        let new_committed = vec![tok(10, "テスト"), tok(11, "です"), tok(12, "次へ")];
        let result = strip_post_trim_overlap_impl(&committed, new_committed);
        let ids: Vec<u32> = result.iter().map(|t| t.token_id).collect();
        assert_eq!(ids, vec![12]);
    }

    #[test]
    fn test_strip_post_trim_overlap_all_contained() {
        let committed = vec![tok(1, "これは"), tok(2, "テストです")];
        let new_committed = vec![tok(10, "はテス")];
        assert!(strip_post_trim_overlap_impl(&committed, new_committed).is_empty());
    }
}
