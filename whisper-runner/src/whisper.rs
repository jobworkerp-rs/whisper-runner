// Batch decoder, derived from
// https://github.com/huggingface/candle/blob/main/candle-examples/examples/whisper/main.rs
// and following openai/whisper `transcribe.py` / `decoding.py`.
// TODO:
// - Batch size greater than 1.
// - More token filters (SuppressBlanks).

use std::sync::Arc;

use crate::audio::mel::MelConverter;
use crate::audio::window::PcmWindow;
use crate::audio::{HOP_LENGTH, N_FRAMES, SAMPLE_RATE};
use anyhow::{Error as E, Result, anyhow};
use candle_core::{Device, IndexOp, Tensor};
use candle_transformers::models::whisper::TEMPERATURES;
use candle_wrapper::whisper::WhisperWrapper;
use rand::SeedableRng;
use tokenizers::Tokenizer;
use whisper_lib::whisper::{
    Task,
    quality::{self, LogprobStats},
    sampling::{select_token, token_prob},
    segment::{DecodingResult, Segment},
    timestamp_rules::{TimestampRules, window_advance},
    token_utils::{SpecialTokens, build_suppress_tokens, resolve_special_tokens},
};

/// Samples per timestamp step: one encoder position spans two mel frames (0.02s).
const SAMPLES_PER_TIMESTAMP: usize = 2 * HOP_LENGTH;

pub struct Decoder {
    model: WhisperWrapper,
    rng: rand::rngs::StdRng,
    task: Task,
    tokenizer: Tokenizer,
    suppress_tokens: Tensor,
    special: SpecialTokens,
    /// `<|0.00|>` when timestamps are enabled, `None` otherwise.
    timestamp_begin: Option<u32>,
    language_token: Option<u32>,
}

impl Decoder {
    /// Resets decoder state for reuse between run() calls.
    pub fn reset(&mut self, seed: u64, language_token: Option<u32>) {
        self.model.reset_kv_cache();
        self.rng = rand::rngs::StdRng::seed_from_u64(seed);
        self.language_token = language_token;
    }

    pub fn set_language_token(&mut self, language_token: Option<u32>) {
        self.language_token = language_token;
    }

    pub fn config(&self) -> &candle_transformers::models::whisper::Config {
        self.model.config()
    }

    pub fn model(&mut self) -> &mut WhisperWrapper {
        &mut self.model
    }

    pub fn model_ref(&self) -> &WhisperWrapper {
        &self.model
    }

    pub fn tokenizer(&self) -> &Tokenizer {
        &self.tokenizer
    }

    /// Detect language using internal model and tokenizer references,
    /// avoiding split borrow issues at the call site.
    pub fn detect_language(&mut self, mel: &Tensor) -> Result<u32> {
        whisper_lib::whisper::multilingual::detect_language(&mut self.model, &self.tokenizer, mel)
    }

    pub fn new(
        model: WhisperWrapper,
        tokenizer: Tokenizer,
        seed: u64,
        device: Arc<Device>,
        language_token: Option<u32>,
        task: Task,
        timestamps: bool,
    ) -> Result<Self> {
        let special = resolve_special_tokens(&tokenizer)?;
        let suppress_tokens =
            build_suppress_tokens(model.config(), &tokenizer, timestamps, &device)?;
        Ok(Self {
            model,
            rng: rand::rngs::StdRng::seed_from_u64(seed),
            tokenizer,
            task,
            suppress_tokens,
            timestamp_begin: timestamps.then_some(special.timestamp_begin),
            special,
            language_token,
        })
    }

    fn decode(&mut self, audio_features: &Tensor, t: f64) -> Result<DecodingResult> {
        let mut tokens = self.prompt_tokens();
        let model = &mut self.model;
        let sample_len = model.config().max_target_positions / 2;
        let mut logprobs = LogprobStats::default();
        let mut no_speech_prob = f64::NAN;
        let sample_begin = tokens.len();
        let timestamp_rules = self
            .timestamp_begin
            .map(|begin| TimestampRules::new(self.special.eot_token, begin, sample_begin));
        for i in 0..sample_len {
            let tokens_t = Tensor::new(tokens.as_slice(), audio_features.device())?;

            // The model expects a batch dim but this inference loop does not handle
            // it so we add it at this point.
            let tokens_t = tokens_t.unsqueeze(0)?;
            let ys = model.decoder_forward(&tokens_t, audio_features, i == 0)?;

            // Extract the no speech probability on the first iteration by looking at the first
            // token logits and the probability for the according token.
            if i == 0 {
                let logits: Vec<f32> = model
                    .decoder_final_linear(&ys.i(..1)?)?
                    .i(0)?
                    .i(0)?
                    .to_vec1()?;
                no_speech_prob = token_prob(&logits, self.special.no_speech_token);
            }

            let (_, seq_len, _) = ys.dims3()?;
            let logits = model
                .decoder_final_linear(&ys.i((..1, seq_len - 1..))?)?
                .i(0)?
                .i(0)?;
            let mut logits: Vec<f32> = logits.broadcast_add(&self.suppress_tokens)?.to_vec1()?;
            if let Some(rules) = &timestamp_rules {
                rules.apply(&tokens, &mut logits);
            }
            let (next_token, logprob) = select_token(&logits, t, &mut self.rng)?;
            tokens.push(next_token);
            // EOT is part of the average, as in openai/whisper.
            logprobs.push(logprob);
            if next_token == self.special.eot_token
                || tokens.len() > model.config().max_target_positions
            {
                break;
            }
        }
        let text = self.tokenizer.decode(&tokens, true).map_err(E::msg)?;
        // Timestamp tags would distort the repetition measure.
        let text_tokens: Vec<u32> = tokens[sample_begin..]
            .iter()
            .copied()
            .filter(|&t| self.timestamp_begin.is_none_or(|begin| t < begin))
            .collect();
        let plain_text = self.tokenizer.decode(&text_tokens, true).map_err(E::msg)?;

        Ok(DecodingResult {
            tokens,
            text,
            avg_logprob: logprobs.average(),
            no_speech_prob,
            temperature: t,
            compression_ratio: quality::compression_ratio(plain_text.trim()),
        })
    }

    fn prompt_tokens(&self) -> Vec<u32> {
        let mut tokens = vec![self.special.sot_token];
        tokens.extend(self.language_token);
        tokens.push(match self.task {
            Task::Transcribe => self.special.transcribe_token,
            Task::Translate => self.special.translate_token,
        });
        if self.timestamp_begin.is_none() {
            tokens.push(self.special.no_timestamps_token);
        }
        tokens
    }

    /// Drops the unfinished trailing segment (it is re-decoded from the next
    /// window) and returns how many samples of the window were consumed.
    fn consume_window(&self, dr: &mut DecodingResult, window_samples: usize) -> Result<usize> {
        let Some(timestamp_begin) = self.timestamp_begin else {
            return Ok(window_samples);
        };
        let sample_begin = self.prompt_tokens().len();
        let sampled = &dr.tokens[sample_begin..];
        let sampled = sampled
            .strip_suffix(&[self.special.eot_token])
            .unwrap_or(sampled);
        let advance = window_advance(sampled, timestamp_begin);
        if advance.keep_tokens < sampled.len() {
            dr.tokens.truncate(sample_begin + advance.keep_tokens);
            dr.text = self.tokenizer.decode(&dr.tokens, true).map_err(E::msg)?;
        }
        Ok(resume_samples(advance.resume_at, window_samples))
    }

    fn decode_with_fallback(&mut self, mel: &Tensor) -> Result<DecodingResult> {
        // The encoder output does not depend on the temperature.
        let audio_features = self.model.encoder_forward(mel, true)?;
        tracing::debug!("audio features: {:?}", audio_features.dims());
        for (i, &t) in TEMPERATURES.iter().enumerate() {
            let dr: Result<DecodingResult> = self.decode(&audio_features, t);
            if i == TEMPERATURES.len() - 1 {
                return dr;
            }
            // On errors, we try again with a different temperature.
            match dr {
                Ok(dr) => {
                    if !quality::needs_fallback(&dr) {
                        return Ok(dr);
                    }
                }
                Err(err) => {
                    tracing::debug!("Error running at {t}: {err}")
                }
            }
        }
        Err(anyhow!("should not happen (failed decoding: {:?})", mel))
    }

    /// Runs transcription over the windowed audio. Each window starts where the
    /// previous one's last completed segment ended (or right after it when the
    /// whole window was consumed).
    pub fn run(&mut self, window: &mut PcmWindow, mel: &MelConverter) -> Result<Vec<Segment>> {
        let mut segments = vec![];
        let start_time = std::time::Instant::now();
        while let Some(samples) = window.next_window()? {
            let window_samples = samples.len();
            let tensor = mel.to_tensor(samples)?;
            let (_, _, content_frames) = tensor.dims3()?;
            let mel_segment = tensor.narrow(2, 0, content_frames.min(N_FRAMES))?;
            let offset = window.offset_samples();
            let mut dr = self.decode_with_fallback(&mel_segment)?;

            let advance = if quality::is_no_speech(&dr) {
                tracing::debug!("no speech detected, skipping {offset} {dr:?}");
                window_samples
            } else {
                let advance = self.consume_window(&mut dr, window_samples)?;
                let segment = Segment {
                    start: offset as f64 / SAMPLE_RATE as f64,
                    duration: advance as f64 / SAMPLE_RATE as f64,
                    dr,
                    timestamp_adjusted: false,
                };
                if self.timestamp_begin.is_some() {
                    self.print_relative_timestamp(&segment)?;
                }
                tracing::debug!(
                    "{offset}+{advance}/{window_samples}: {segment:?}, in {:?}",
                    start_time.elapsed()
                );
                segments.push(segment);
                advance
            };
            window.advance(advance);
        }
        Ok(segments)
    }

    fn print_relative_timestamp(&self, segment: &Segment) -> Result<()> {
        let Some(timestamp_begin) = self.timestamp_begin else {
            return Ok(());
        };
        tracing::info!(
            "{:.1}s -- {:.1}s",
            segment.start,
            segment.start + segment.duration,
        );
        let mut tokens_to_decode = vec![];
        let mut prev_timestamp_s = 0f32;
        for &token in segment.dr.tokens.iter() {
            if token == self.special.sot_token || token == self.special.eot_token {
                continue;
            }
            if token >= timestamp_begin {
                let timestamp_s = (token - timestamp_begin) as f32 * 0.02;
                if !tokens_to_decode.is_empty() {
                    let text = self
                        .tokenizer
                        .decode(&tokens_to_decode, true)
                        .map_err(E::msg)?;
                    tracing::info!("  {:.1}s-{:.1}s: {}", prev_timestamp_s, timestamp_s, text);
                    tokens_to_decode.clear()
                }
                prev_timestamp_s = timestamp_s;
            } else {
                tokens_to_decode.push(token)
            }
        }
        if !tokens_to_decode.is_empty() {
            let text = self
                .tokenizer
                .decode(&tokens_to_decode, true)
                .map_err(E::msg)?;
            if !text.is_empty() {
                tracing::info!("  {:.1}s-...: {}", prev_timestamp_s, text);
            }
            tokens_to_decode.clear()
        }
        Ok(())
    }
}

/// Samples to advance for a resume point, or the whole window when `None`.
/// Kept within `1..=window_samples` so that decoding always makes progress.
fn resume_samples(resume_at: Option<u32>, window_samples: usize) -> usize {
    match resume_at {
        Some(index) => {
            (index as usize * SAMPLES_PER_TIMESTAMP).clamp(1.min(window_samples), window_samples)
        }
        None => window_samples,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn resume_samples_converts_timestamp_index() {
        // <|2.00|> is index 100 -> 2s at 16kHz
        assert_eq!(resume_samples(Some(100), 480_000), 32_000);
        assert_eq!(resume_samples(None, 480_000), 480_000);
    }

    #[test]
    fn resume_samples_is_clamped_to_window() {
        // Resume point beyond a short final window.
        assert_eq!(resume_samples(Some(50), 16_000 - 1), 16_000 - 1);
        // Zero-length progress must not stall the decoder.
        assert_eq!(resume_samples(Some(0), 480_000), 1);
    }
}
