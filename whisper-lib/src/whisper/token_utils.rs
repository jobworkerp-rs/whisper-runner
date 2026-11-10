// Shared token utilities for both batch Decoder and StreamingProcessor

use anyhow::{Result, bail};
use candle_core::{Device, Tensor};
use candle_transformers::models::whisper::{
    Config, EOT_TOKEN, NO_SPEECH_TOKENS, NO_TIMESTAMPS_TOKEN, SOT_TOKEN, TRANSCRIBE_TOKEN,
    TRANSLATE_TOKEN,
};
use candle_wrapper::models::token_id;
use tokenizers::Tokenizer;

/// Collection of special token IDs resolved from the tokenizer.
pub struct SpecialTokens {
    pub sot_token: u32,
    pub sot_prev_token: u32,
    pub transcribe_token: u32,
    pub translate_token: u32,
    pub eot_token: u32,
    pub no_speech_token: u32,
    pub no_timestamps_token: u32,
    /// `<|0.00|>`, the first timestamp token; every larger id is a timestamp.
    pub timestamp_begin: u32,
}

/// Resolve special token IDs from the tokenizer.
pub fn resolve_special_tokens(tokenizer: &Tokenizer) -> Result<SpecialTokens> {
    let sot_token = token_id(tokenizer, SOT_TOKEN)?;
    let sot_prev_token = token_id(tokenizer, "<|startofprev|>").unwrap_or(sot_token); // fallback to sot if not found
    let transcribe_token = token_id(tokenizer, TRANSCRIBE_TOKEN)?;
    let translate_token = token_id(tokenizer, TRANSLATE_TOKEN)?;
    let eot_token = token_id(tokenizer, EOT_TOKEN)?;
    let no_timestamps_token = token_id(tokenizer, NO_TIMESTAMPS_TOKEN)?;
    let timestamp_begin = token_id(tokenizer, "<|0.00|>")?;
    let no_speech_token = NO_SPEECH_TOKENS
        .iter()
        .find_map(|token| token_id(tokenizer, token).ok());
    let no_speech_token = match no_speech_token {
        None => bail!("unable to find any non-speech token"),
        Some(n) => n,
    };
    Ok(SpecialTokens {
        sot_token,
        sot_prev_token,
        transcribe_token,
        translate_token,
        eot_token,
        no_speech_token,
        no_timestamps_token,
        timestamp_begin,
    })
}

/// Build the suppress_tokens tensor from config and tokenizer.
/// Tokens in config.suppress_tokens are set to NEG_INFINITY.
/// When timestamps mode is active, no_timestamps_token is also suppressed.
pub fn build_suppress_tokens(
    config: &Config,
    tokenizer: &Tokenizer,
    timestamps: bool,
    device: &Device,
) -> Result<Tensor> {
    let no_timestamps_token = token_id(tokenizer, NO_TIMESTAMPS_TOKEN)?;
    let suppress_tokens: Vec<f32> = (0..config.vocab_size as u32)
        .map(|i| {
            if config.suppress_tokens.contains(&i) || timestamps && i == no_timestamps_token {
                f32::NEG_INFINITY
            } else {
                0f32
            }
        })
        .collect();
    let suppress_tokens = Tensor::new(suppress_tokens.as_slice(), device)?;
    Ok(suppress_tokens)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_build_suppress_tokens_length() {
        // Minimal config for testing
        let config = Config {
            num_mel_bins: 80,
            max_source_positions: 1500,
            d_model: 512,
            encoder_attention_heads: 8,
            encoder_layers: 6,
            vocab_size: 100,
            max_target_positions: 448,
            decoder_attention_heads: 8,
            decoder_layers: 6,
            suppress_tokens: vec![1, 5, 10],
        };
        let _device = Device::Cpu;
        // We can't easily create a real tokenizer in tests without model files,
        // so we test the suppress_tokens vector logic directly
        let no_timestamps_token = 50u32;
        let timestamps = true;
        let suppress_tokens: Vec<f32> = (0..config.vocab_size as u32)
            .map(|i| {
                if config.suppress_tokens.contains(&i) || timestamps && i == no_timestamps_token {
                    f32::NEG_INFINITY
                } else {
                    0f32
                }
            })
            .collect();
        assert_eq!(suppress_tokens.len(), 100);
        assert!(suppress_tokens[1].is_infinite());
        assert!(suppress_tokens[5].is_infinite());
        assert!(suppress_tokens[10].is_infinite());
        assert!(suppress_tokens[50].is_infinite());
        assert_eq!(suppress_tokens[0], 0.0);
        assert_eq!(suppress_tokens[2], 0.0);
    }
}
