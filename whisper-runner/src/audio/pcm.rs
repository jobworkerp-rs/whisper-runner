//! PCM data processing utilities for direct audio input.
//!
//! This module handles raw PCM audio data conversion and validation
//! for use with the Whisper speech recognition model.

use anyhow::{Result, bail};

use super::SAMPLE_RATE;

/// Maximum allowed PCM duration in seconds (10 minutes)
pub const MAX_PCM_DURATION_SEC: usize = 600;

/// Default sample rate (Whisper's native rate, as u32 for Protobuf compatibility)
pub const DEFAULT_SAMPLE_RATE: u32 = SAMPLE_RATE as u32;

/// Default bits per sample (16-bit signed integer)
pub const DEFAULT_BITS_PER_SAMPLE: u32 = 16;

/// Default number of channels (mono)
pub const DEFAULT_CHANNELS: u32 = 1;

/// Validated and normalized PCM parameters
#[derive(Debug, Clone)]
pub struct PcmParams {
    pub sample_rate: u32,
    pub channels: u32,
    pub bits_per_sample: u32,
}

impl Default for PcmParams {
    fn default() -> Self {
        Self {
            sample_rate: DEFAULT_SAMPLE_RATE,
            channels: DEFAULT_CHANNELS,
            bits_per_sample: DEFAULT_BITS_PER_SAMPLE,
        }
    }
}

/// Validates PCM parameters and applies defaults for missing values.
///
/// # Arguments
/// * `sample_rate` - Sample rate in Hz (None for default 16000)
/// * `channels` - Number of audio channels (None for default 1)
/// * `bits_per_sample` - Bits per sample (None for default 16)
/// * `pcm_len` - Length of PCM data in bytes
///
/// # Returns
/// Validated `PcmParams` or error if validation fails
pub fn validate_and_normalize_pcm_args(
    sample_rate: Option<u32>,
    channels: Option<u32>,
    bits_per_sample: Option<u32>,
    pcm_len: usize,
) -> Result<PcmParams> {
    let sample_rate = sample_rate.unwrap_or(DEFAULT_SAMPLE_RATE);
    let channels = channels.unwrap_or(DEFAULT_CHANNELS);
    let bits_per_sample = bits_per_sample.unwrap_or(DEFAULT_BITS_PER_SAMPLE);

    // Validate sample rate
    if sample_rate == 0 || sample_rate > 192000 {
        bail!(
            "Invalid sample rate: {}. Must be between 1 and 192000 Hz",
            sample_rate
        );
    }

    // Validate channels
    if channels == 0 || channels > 8 {
        bail!(
            "Invalid channel count: {}. Must be between 1 and 8",
            channels
        );
    }

    // Validate bits per sample
    if bits_per_sample != 16 && bits_per_sample != 32 {
        bail!(
            "Invalid bits per sample: {}. Only 16 (i16) and 32 (f32) are supported",
            bits_per_sample
        );
    }

    // Calculate and validate duration
    let bytes_per_sample = bits_per_sample / 8;
    let bytes_per_frame = bytes_per_sample * channels;
    if pcm_len == 0 {
        bail!("PCM data is empty");
    }
    if !pcm_len.is_multiple_of(bytes_per_frame as usize) {
        bail!(
            "PCM data length {} is not aligned with frame size {} (channels={}, bits={})",
            pcm_len,
            bytes_per_frame,
            channels,
            bits_per_sample
        );
    }

    let num_frames = pcm_len / bytes_per_frame as usize;
    let duration_sec = num_frames as f64 / sample_rate as f64;
    if duration_sec > MAX_PCM_DURATION_SEC as f64 {
        bail!(
            "PCM duration {:.1}s exceeds maximum allowed {}s",
            duration_sec,
            MAX_PCM_DURATION_SEC
        );
    }

    Ok(PcmParams {
        sample_rate,
        channels,
        bits_per_sample,
    })
}

/// One-shot decode: validate proto-supplied PCM header values and
/// convert the payload into mono f32 samples. Used by every PluginV2
/// method that accepts PCM bytes from a proto arg.
pub fn decode_pcm_bytes(
    pcm: &[u8],
    sample_rate: Option<u32>,
    channels: Option<u32>,
    bits_per_sample: Option<u32>,
) -> Result<(PcmParams, Vec<f32>)> {
    let params =
        validate_and_normalize_pcm_args(sample_rate, channels, bits_per_sample, pcm.len())?;
    let samples = bytes_to_f32_samples(pcm, &params)?;
    Ok((params, samples))
}

/// Convert raw PCM bytes to mono f32 samples per the given params.
pub fn bytes_to_f32_samples(pcm_data: &[u8], params: &PcmParams) -> Result<Vec<f32>> {
    let samples = match params.bits_per_sample {
        16 => convert_i16_to_f32(pcm_data)?,
        32 => convert_f32_bytes(pcm_data)?,
        _ => bail!("Unsupported bits per sample: {}", params.bits_per_sample),
    };

    // Convert to mono if stereo or multi-channel
    if params.channels > 1 {
        Ok(mix_to_mono(&samples, params.channels as usize))
    } else {
        Ok(samples)
    }
}

/// Converts 16-bit signed integer PCM to f32 samples.
///
/// Input: Little-endian i16 samples
/// Output: f32 samples normalized to [-1.0, 1.0]
fn convert_i16_to_f32(pcm_data: &[u8]) -> Result<Vec<f32>> {
    if !pcm_data.len().is_multiple_of(2) {
        bail!("PCM data length must be even for 16-bit samples");
    }

    let samples: Vec<f32> = pcm_data
        .as_chunks::<2>()
        .0
        .iter()
        .map(|&chunk| {
            let sample = i16::from_le_bytes(chunk);
            // Clamp needed because i16::MIN / i16::MAX slightly exceeds -1.0
            (sample as f32 / i16::MAX as f32).clamp(-1.0, 1.0)
        })
        .collect();

    Ok(samples)
}

/// Converts 32-bit float PCM bytes to f32 samples.
///
/// Input: Little-endian f32 samples
/// Output: f32 samples (assumed already normalized)
fn convert_f32_bytes(pcm_data: &[u8]) -> Result<Vec<f32>> {
    if !pcm_data.len().is_multiple_of(4) {
        bail!("PCM data length must be multiple of 4 for 32-bit float samples");
    }

    let samples: Vec<f32> = pcm_data
        .as_chunks::<4>()
        .0
        .iter()
        .map(|&chunk| f32::from_le_bytes(chunk))
        .collect();

    Ok(samples)
}

/// Mixes multi-channel audio to mono by averaging all channels.
fn mix_to_mono(samples: &[f32], channels: usize) -> Vec<f32> {
    if channels == 1 {
        return samples.to_vec();
    }

    samples
        .chunks_exact(channels)
        .map(|frame| frame.iter().sum::<f32>() / channels as f32)
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_validate_default_params() {
        let params = validate_and_normalize_pcm_args(None, None, None, 3200).unwrap();
        assert_eq!(params.sample_rate, 16000);
        assert_eq!(params.channels, 1);
        assert_eq!(params.bits_per_sample, 16);
    }

    #[test]
    fn test_validate_custom_params() {
        let params =
            validate_and_normalize_pcm_args(Some(48000), Some(2), Some(16), 19200).unwrap();
        assert_eq!(params.sample_rate, 48000);
        assert_eq!(params.channels, 2);
        assert_eq!(params.bits_per_sample, 16);
    }

    #[test]
    fn test_validate_invalid_sample_rate() {
        let result = validate_and_normalize_pcm_args(Some(0), None, None, 3200);
        assert!(result.is_err());
        assert!(result.unwrap_err().to_string().contains("sample rate"));
    }

    #[test]
    fn test_validate_invalid_channels() {
        let result = validate_and_normalize_pcm_args(None, Some(0), None, 3200);
        assert!(result.is_err());
        assert!(result.unwrap_err().to_string().contains("channel"));
    }

    #[test]
    fn test_validate_invalid_bits() {
        let result = validate_and_normalize_pcm_args(None, None, Some(24), 3200);
        assert!(result.is_err());
        assert!(result.unwrap_err().to_string().contains("bits per sample"));
    }

    #[test]
    fn test_validate_empty_data() {
        let result = validate_and_normalize_pcm_args(None, None, None, 0);
        assert!(result.is_err());
        assert!(result.unwrap_err().to_string().contains("empty"));
    }

    #[test]
    fn test_validate_unaligned_data() {
        // 3 bytes is not aligned for 16-bit mono (need multiple of 2)
        let result = validate_and_normalize_pcm_args(None, None, None, 3);
        assert!(result.is_err());
        assert!(result.unwrap_err().to_string().contains("aligned"));
    }

    #[test]
    fn test_validate_duration_exceeded() {
        // 10 minutes at 16kHz, 16-bit mono = 16000 * 600 * 2 = 19,200,000 bytes
        // Try 11 minutes
        let eleven_min_bytes = 16000 * 660 * 2;
        let result = validate_and_normalize_pcm_args(None, None, None, eleven_min_bytes);
        assert!(result.is_err());
        assert!(result.unwrap_err().to_string().contains("exceeds maximum"));
    }

    #[test]
    fn test_convert_i16_to_f32() {
        // Test with max positive value
        let max_positive = i16::MAX.to_le_bytes();
        let samples = convert_i16_to_f32(&max_positive).unwrap();
        assert_eq!(samples.len(), 1);
        assert!((samples[0] - 1.0).abs() < 0.0001);

        // Test with zero
        let zero = 0i16.to_le_bytes();
        let samples = convert_i16_to_f32(&zero).unwrap();
        assert_eq!(samples[0], 0.0);

        // Test with negative value
        let negative = (-16384i16).to_le_bytes();
        let samples = convert_i16_to_f32(&negative).unwrap();
        assert!(samples[0] < 0.0);
    }

    #[test]
    fn test_convert_f32_bytes() {
        let value = 0.5f32;
        let bytes = value.to_le_bytes();
        let samples = convert_f32_bytes(&bytes).unwrap();
        assert_eq!(samples.len(), 1);
        assert!((samples[0] - 0.5).abs() < 0.0001);
    }

    #[test]
    fn test_mix_to_mono() {
        // Stereo to mono: average of left and right
        let stereo = vec![0.5, -0.5, 1.0, 0.0];
        let mono = mix_to_mono(&stereo, 2);
        assert_eq!(mono.len(), 2);
        assert!((mono[0] - 0.0).abs() < 0.0001); // (0.5 + -0.5) / 2
        assert!((mono[1] - 0.5).abs() < 0.0001); // (1.0 + 0.0) / 2
    }

    #[test]
    fn test_bytes_to_f32_samples_stereo() {
        // Create stereo 16-bit samples: L=0x4000, R=0x4000 (both ~0.5)
        let left = 0x4000i16.to_le_bytes();
        let right = 0x4000i16.to_le_bytes();
        let stereo_data: Vec<u8> = [left, right].concat();

        let params = PcmParams {
            sample_rate: 16000,
            channels: 2,
            bits_per_sample: 16,
        };

        let samples = bytes_to_f32_samples(&stereo_data, &params).unwrap();
        assert_eq!(samples.len(), 1); // Mixed to mono
        assert!(samples[0] > 0.4 && samples[0] < 0.6);
    }
}
