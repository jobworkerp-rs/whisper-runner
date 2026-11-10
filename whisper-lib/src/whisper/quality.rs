// Decoding quality metrics and the temperature-fallback decision, following
// openai/whisper `transcribe.py` / `decoding.py`.

use super::segment::DecodingResult;

pub use candle_transformers::models::whisper::{
    COMPRESSION_RATIO_THRESHOLD, LOGPROB_THRESHOLD, NO_SPEECH_THRESHOLD,
};

/// Accumulates log probabilities of sampled tokens (including EOT) so that
/// the prompt tokens never dilute the average.
#[derive(Debug, Default, Clone)]
pub struct LogprobStats {
    sum: f64,
    count: usize,
}

impl LogprobStats {
    pub fn push(&mut self, logprob: f64) {
        self.sum += logprob;
        self.count += 1;
    }

    /// Mean log probability; `-inf` (no confidence) when nothing was sampled.
    pub fn average(&self) -> f64 {
        if self.count == 0 {
            f64::NEG_INFINITY
        } else {
            self.sum / self.count as f64
        }
    }
}

/// Ratio of UTF-8 byte length to its zlib-compressed length. High values mean
/// repetitive (likely hallucinated) text.
pub fn compression_ratio(text: &str) -> f64 {
    use flate2::{Compression, write::ZlibEncoder};
    use std::io::Write;

    let bytes = text.as_bytes();
    let mut encoder = ZlibEncoder::new(Vec::new(), Compression::default());
    // Writing into a Vec cannot fail.
    encoder.write_all(bytes).expect("in-memory zlib write");
    let compressed = encoder.finish().expect("in-memory zlib finish");
    bytes.len() as f64 / compressed.len() as f64
}

/// Whether the result is poor enough to retry at a higher temperature.
/// Low-confidence silence is accepted as is, since retrying cannot help.
pub fn needs_fallback(dr: &DecodingResult) -> bool {
    let poor =
        dr.compression_ratio > COMPRESSION_RATIO_THRESHOLD || dr.avg_logprob < LOGPROB_THRESHOLD;
    poor && !is_no_speech(dr)
}

/// Whether the window should be treated as silence and skipped.
pub fn is_no_speech(dr: &DecodingResult) -> bool {
    dr.no_speech_prob > NO_SPEECH_THRESHOLD && dr.avg_logprob < LOGPROB_THRESHOLD
}

#[cfg(test)]
mod tests {
    use super::*;

    fn dr(compression_ratio: f64, avg_logprob: f64, no_speech_prob: f64) -> DecodingResult {
        DecodingResult {
            avg_logprob,
            no_speech_prob,
            compression_ratio,
            ..Default::default()
        }
    }

    #[test]
    fn logprob_average_over_sampled_tokens() {
        let mut stats = LogprobStats::default();
        for lp in [-0.1, -0.2, -0.6] {
            stats.push(lp);
        }
        assert!((stats.average() - (-0.3)).abs() < 1e-12);
    }

    #[test]
    fn logprob_average_without_samples_is_negative_infinity() {
        assert_eq!(LogprobStats::default().average(), f64::NEG_INFINITY);
    }

    #[test]
    fn compression_ratio_detects_repetition() {
        let repetitive = "ありがとうございました。".repeat(30);
        assert!(compression_ratio(&repetitive) > COMPRESSION_RATIO_THRESHOLD);
        let normal = "Many animals of even complex structure which live parasitically within others are wholly devoid of an alimentary cavity.";
        assert!(compression_ratio(normal) < COMPRESSION_RATIO_THRESHOLD);
    }

    #[test]
    fn compression_ratio_of_empty_text_is_zero() {
        assert_eq!(compression_ratio(""), 0.0);
    }

    #[test]
    fn fallback_on_repetition_even_if_no_speech_is_likely() {
        assert!(needs_fallback(&dr(3.0, -0.2, 0.9)));
    }

    #[test]
    fn fallback_on_low_logprob() {
        assert!(needs_fallback(&dr(1.0, -1.5, 0.1)));
    }

    #[test]
    fn no_fallback_for_low_confidence_silence() {
        assert!(!needs_fallback(&dr(1.0, -1.5, 0.9)));
        assert!(is_no_speech(&dr(1.0, -1.5, 0.9)));
    }

    #[test]
    fn thresholds_are_exclusive() {
        let at = dr(
            COMPRESSION_RATIO_THRESHOLD,
            LOGPROB_THRESHOLD,
            NO_SPEECH_THRESHOLD,
        );
        assert!(!needs_fallback(&at));
        assert!(!is_no_speech(&at));
        assert!(
            !is_no_speech(&dr(1.0, -1.5, 0.1)),
            "speech with low confidence is kept"
        );
    }

    #[test]
    fn nan_compression_ratio_does_not_trigger_fallback() {
        assert!(!needs_fallback(&dr(f64::NAN, -0.2, 0.1)));
    }
}
