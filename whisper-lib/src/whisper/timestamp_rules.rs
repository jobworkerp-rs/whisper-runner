// Timestamp-token rules for decoding: the logit filter (port of openai/whisper
// `ApplyTimestampRules`) and the window seek decision of `transcribe`.
// https://github.com/openai/whisper/blob/main/whisper/decoding.py

use super::sampling::log_sum_exp;

/// Constrains timestamp tokens so that decoded timestamps come in
/// (begin, end) pairs and never go backwards. Without this, low-confidence
/// sampling can emit tags like `<|0.34|>..<|0.22|>`, which turn into
/// segments with negative duration.
#[derive(Debug, Clone)]
pub struct TimestampRules {
    eot_token: u32,
    timestamp_begin: u32,
    sample_begin: usize,
    max_initial_timestamp_index: u32,
}

impl TimestampRules {
    /// Same as openai/whisper default `max_initial_timestamp=1.0` (0.02s per token).
    pub const DEFAULT_MAX_INITIAL_TIMESTAMP_INDEX: u32 = 50;

    /// * `timestamp_begin` - token id of `<|0.00|>`
    /// * `sample_begin` - prompt length; tokens at or after this index are sampled ones
    pub fn new(eot_token: u32, timestamp_begin: u32, sample_begin: usize) -> Self {
        Self {
            eot_token,
            timestamp_begin,
            sample_begin,
            max_initial_timestamp_index: Self::DEFAULT_MAX_INITIAL_TIMESTAMP_INDEX,
        }
    }

    /// Masks (sets to -inf) the logits of tokens forbidden after `tokens`.
    pub fn apply(&self, tokens: &[u32], logits: &mut [f32]) {
        let n = logits.len();
        let ts_begin = (self.timestamp_begin as usize).min(n);
        let sampled = tokens.get(self.sample_begin..).unwrap_or(&[]);
        let is_ts = |t: u32| t >= self.timestamp_begin;

        let last_was_ts = sampled.last().is_some_and(|&t| is_ts(t));
        let penultimate_was_ts = sampled.len() < 2 || is_ts(sampled[sampled.len() - 2]);
        if last_was_ts {
            if penultimate_was_ts {
                // A begin tag (or a closed pair) must be followed by text or EOT.
                mask(logits, ts_begin, n);
            } else {
                // An end tag must be followed by the next begin tag or EOT.
                mask(logits, 0, self.eot_token as usize);
            }
        }

        if let Some(&last_ts) = sampled.iter().rev().find(|&&t| is_ts(t)) {
            // Equal value is allowed only right after an end tag, i.e. the next
            // segment may start where the previous one ended; otherwise the
            // segment must have non-zero length.
            let timestamp_last = if last_was_ts && !penultimate_was_ts {
                last_ts
            } else {
                last_ts + 1
            };
            mask(logits, ts_begin, timestamp_last as usize);
        }

        if sampled.is_empty() {
            mask(logits, 0, ts_begin);
            let last_allowed = ts_begin + self.max_initial_timestamp_index as usize;
            mask(logits, last_allowed + 1, n);
        }

        // Comparing in logit space is equivalent to comparing log-softmax
        // values because both sides share the same normalizer.
        let ts_logsumexp = log_sum_exp(&logits[ts_begin..]);
        let max_text = logits[..ts_begin]
            .iter()
            .copied()
            .fold(f32::NEG_INFINITY, f32::max) as f64;
        if ts_logsumexp > max_text {
            mask(logits, 0, ts_begin);
        }
    }
}

fn mask(logits: &mut [f32], from: usize, to: usize) {
    let to = to.min(logits.len());
    if from < to {
        logits[from..to].fill(f32::NEG_INFINITY);
    }
}

/// How much of a decoded window to consume.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct WindowAdvance {
    /// Number of leading sampled tokens to keep as this window's result.
    pub keep_tokens: usize,
    /// Timestamp index (0.02s steps from the window start) of the last
    /// completed segment's end to resume from; `None` consumes the whole window.
    pub resume_at: Option<u32>,
}

/// Decides how much of a window to consume, following openai/whisper `transcribe`:
/// when the window ends with an unfinished segment, only the tokens up to the
/// last completed segment are kept and decoding resumes from that segment's
/// end, so speech crossing the window boundary is decoded as a whole next time.
///
/// `sampled` excludes the prompt and the trailing EOT.
pub fn window_advance(sampled: &[u32], timestamp_begin: u32) -> WindowAdvance {
    let is_ts = |t: u32| t >= timestamp_begin;
    let single_timestamp_ending = matches!(sampled, [.., a, b] if !is_ts(*a) && is_ts(*b));
    // Index of the begin tag in the last `<|end|><|begin|>` pair, i.e. right
    // after the last completed segment.
    let last_slice = sampled
        .windows(2)
        .rposition(|w| is_ts(w[0]) && is_ts(w[1]))
        .map(|i| i + 1);
    match last_slice {
        Some(slice) if !single_timestamp_ending => WindowAdvance {
            keep_tokens: slice,
            resume_at: Some(sampled[slice - 1] - timestamp_begin),
        },
        _ => WindowAdvance {
            keep_tokens: sampled.len(),
            resume_at: None,
        },
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::whisper::sampling::select_token;
    use rand::SeedableRng;

    // Tiny synthetic vocabulary: text 0..EOT, EOT, specials, then timestamps.
    const EOT: u32 = 5;
    const TS_BEGIN: u32 = 8;
    const VOCAB: usize = 8 + 101; // timestamps <|0.00|>..<|2.00|>
    const PROMPT: [u32; 2] = [6, 7];

    fn ts(sec: f64) -> u32 {
        TS_BEGIN + (sec / 0.02).round() as u32
    }
    fn rules() -> TimestampRules {
        TimestampRules::new(EOT, TS_BEGIN, PROMPT.len())
    }
    fn seq(sampled: &[u32]) -> Vec<u32> {
        let mut v = PROMPT.to_vec();
        v.extend_from_slice(sampled);
        v
    }
    // Text-favoring logits so that the "timestamps win" rule stays inactive
    // and only the structural rules are observed.
    fn masked(sampled: &[u32]) -> Vec<f32> {
        let mut logits: Vec<f32> = (0..VOCAB as u32)
            .map(|t| if t < TS_BEGIN { 10.0 } else { 0.0 })
            .collect();
        rules().apply(&seq(sampled), &mut logits);
        logits
    }
    fn allowed(logits: &[f32], token: u32) -> bool {
        logits[token as usize].is_finite()
    }

    #[test]
    fn first_token_must_be_timestamp_within_initial_limit() {
        let l = masked(&[]);
        assert!((0..TS_BEGIN).all(|t| !allowed(&l, t)), "text/eot forbidden");
        assert!(allowed(&l, ts(0.0)));
        assert!(allowed(&l, ts(1.0)));
        assert!(!allowed(&l, ts(1.02)), "beyond max initial timestamp");
    }

    #[test]
    fn after_begin_timestamp_only_text_or_eot() {
        let l = masked(&[ts(0.34)]);
        assert!(allowed(&l, 0));
        assert!(allowed(&l, EOT));
        assert!((TS_BEGIN..VOCAB as u32).all(|t| !allowed(&l, t)));
    }

    #[test]
    fn end_timestamp_must_be_after_begin() {
        // Reproduces the reported `<|0.34|> text <|0.22|>` sequence.
        let l = masked(&[ts(0.34), 1]);
        assert!(!allowed(&l, ts(0.22)), "past timestamp forbidden");
        assert!(!allowed(&l, ts(0.34)), "zero-length segment forbidden");
        assert!(allowed(&l, ts(0.36)));
        assert!(allowed(&l, 2), "text can continue");
    }

    #[test]
    fn after_end_timestamp_no_text_and_no_past_timestamp() {
        let l = masked(&[ts(0.34), 1, ts(0.80)]);
        assert!((0..EOT).all(|t| !allowed(&l, t)), "text forbidden");
        assert!(allowed(&l, EOT));
        assert!(!allowed(&l, ts(0.30)), "past timestamp forbidden");
        assert!(
            allowed(&l, ts(0.80)),
            "next segment may start at previous end"
        );
        assert!(allowed(&l, ts(1.50)));
    }

    #[test]
    fn after_timestamp_pair_only_text_or_eot() {
        let l = masked(&[ts(0.34), 1, ts(0.80), ts(0.90)]);
        assert!(allowed(&l, 1));
        assert!(allowed(&l, EOT));
        assert!((TS_BEGIN..VOCAB as u32).all(|t| !allowed(&l, t)));
    }

    #[test]
    fn timestamps_win_when_their_total_probability_beats_best_text() {
        // Each timestamp is less likely than the best text token,
        // but their sum is larger, so text must be masked.
        let mut logits = vec![f32::NEG_INFINITY; VOCAB];
        logits[1] = 0.0;
        for t in ts(0.36)..ts(0.46) {
            logits[t as usize] = -1.0;
        }
        rules().apply(&seq(&[ts(0.34), 1]), &mut logits);
        assert!(!allowed(&logits, 1));
        assert!(allowed(&logits, ts(0.40)));
    }

    #[test]
    fn text_kept_when_best_text_beats_timestamp_total() {
        let mut logits = vec![f32::NEG_INFINITY; VOCAB];
        logits[1] = 5.0;
        logits[ts(0.40) as usize] = 0.0;
        rules().apply(&seq(&[ts(0.34), 1]), &mut logits);
        assert!(allowed(&logits, 1));
        assert!(allowed(&logits, ts(0.40)));
    }

    #[test]
    fn masked_past_timestamp_never_selected_even_if_most_likely() {
        let mut logits = vec![0f32; VOCAB];
        logits[ts(0.22) as usize] = 100.0;
        rules().apply(&seq(&[ts(0.34), 1]), &mut logits);
        let mut rng = rand::rngs::StdRng::seed_from_u64(0);
        assert_ne!(select_token(&logits, 0.0, &mut rng).unwrap().0, ts(0.22));
        for _ in 0..200 {
            assert_ne!(select_token(&logits, 1.0, &mut rng).unwrap().0, ts(0.22));
        }
    }

    // Kept tokens end at the end tag of the last completed segment; the
    // following begin tag belongs to the segment re-decoded in the next window.
    fn advance(sampled: &[u32]) -> WindowAdvance {
        window_advance(sampled, TS_BEGIN)
    }

    #[test]
    fn unfinished_tail_resumes_from_last_completed_segment() {
        // <|0.00|> a <|1.00|><|1.20|> b <|2.00|><|2.40|> c (cut by window end)
        let sampled = [ts(0.0), 1, ts(1.0), ts(1.2), 2, ts(2.0), ts(2.4), 3];
        assert_eq!(
            advance(&sampled),
            WindowAdvance {
                keep_tokens: 6,
                resume_at: Some(100)
            }
        );
    }

    #[test]
    fn complete_or_unpaired_endings_consume_whole_window() {
        for sampled in [
            vec![ts(0.0), 1, ts(1.0), ts(1.2), 2, ts(2.0)], // single timestamp ending
            vec![ts(0.0), 1, ts(1.0)],                      // one segment, no pair
            vec![ts(0.0), 1, 2],                            // unfinished, no pair
            vec![1, 2, 3],                                  // timestamps disabled
            vec![],
        ] {
            assert_eq!(
                advance(&sampled),
                WindowAdvance {
                    keep_tokens: sampled.len(),
                    resume_at: None
                },
                "{sampled:?}"
            );
        }
    }

    #[test]
    fn resume_at_zero_is_reported_as_is() {
        // Clamping to make progress is the caller's job (it knows the window size).
        assert_eq!(
            advance(&[ts(0.0), ts(0.0), 2]),
            WindowAdvance {
                keep_tokens: 1,
                resume_at: Some(0)
            }
        );
    }
}
