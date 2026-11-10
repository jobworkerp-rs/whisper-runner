// Token selection over (masked) logits, kept on the CPU so that logit
// filters such as `TimestampRules` can run in between.

use anyhow::{Result, anyhow};
use rand::{
    Rng,
    distr::{Distribution, weighted::WeightedIndex},
};

/// Selects the next token and returns it with its log probability under
/// softmax(logits) (not tempered): argmax when `temperature` is 0, otherwise
/// samples from softmax(logits / temperature).
/// Fails instead of picking from an invalid distribution when every token is masked.
pub fn select_token<R: Rng + ?Sized>(
    logits: &[f32],
    temperature: f64,
    rng: &mut R,
) -> Result<(u32, f64)> {
    let max =
        max_finite(logits).ok_or_else(|| anyhow!("no selectable token: all logits masked"))?;
    let token = if temperature > 0.0 {
        let weights = logits.iter().map(|&l| {
            if l.is_finite() {
                ((l - max) as f64 / temperature).exp()
            } else {
                0.0
            }
        });
        WeightedIndex::new(weights)?.sample(rng)
    } else {
        logits
            .iter()
            .position(|&l| l == max)
            .ok_or_else(|| anyhow!("no selectable token"))?
    };
    let logprob = logits[token] as f64 - log_sum_exp_with_max(logits, max as f64);
    Ok((token as u32, logprob))
}

/// Softmax probability of `token` under `logits`.
pub fn token_prob(logits: &[f32], token: u32) -> f64 {
    match logits.get(token as usize) {
        Some(&l) if l.is_finite() => (l as f64 - log_sum_exp(logits)).exp(),
        _ => 0.0,
    }
}

pub(crate) fn log_sum_exp(logits: &[f32]) -> f64 {
    match max_finite(logits) {
        None => f64::NEG_INFINITY,
        Some(m) => log_sum_exp_with_max(logits, m as f64),
    }
}

fn log_sum_exp_with_max(logits: &[f32], max: f64) -> f64 {
    let sum: f64 = logits.iter().map(|&l| (l as f64 - max).exp()).sum();
    max + sum.ln()
}

fn max_finite(logits: &[f32]) -> Option<f32> {
    logits
        .iter()
        .copied()
        .filter(|l| l.is_finite())
        .max_by(f32::total_cmp)
}

#[cfg(test)]
mod tests {
    use super::*;
    use rand::SeedableRng;

    #[test]
    fn select_token_argmax_and_sampling_respect_mask() {
        let logits = [f32::NEG_INFINITY, 1.0, 3.0, f32::NEG_INFINITY];
        let mut rng = rand::rngs::StdRng::seed_from_u64(42);
        assert_eq!(select_token(&logits, 0.0, &mut rng).unwrap().0, 2);
        for _ in 0..200 {
            let (t, _) = select_token(&logits, 1.0, &mut rng).unwrap();
            assert!(t == 1 || t == 2);
        }
    }

    #[test]
    fn select_token_returns_untempered_logprob() {
        let logits = [0.0f32, 0.0, f32::NEG_INFINITY];
        let mut rng = rand::rngs::StdRng::seed_from_u64(0);
        for t in [0.0, 0.5] {
            let (token, logprob) = select_token(&logits, t, &mut rng).unwrap();
            assert!(token < 2);
            assert!((logprob - 0.5f64.ln()).abs() < 1e-9);
        }
    }

    #[test]
    fn select_token_fails_when_everything_masked() {
        let logits = [f32::NEG_INFINITY; 4];
        let mut rng = rand::rngs::StdRng::seed_from_u64(0);
        assert!(select_token(&logits, 0.0, &mut rng).is_err());
        assert!(select_token(&logits, 1.0, &mut rng).is_err());
    }

    #[test]
    fn token_prob_is_softmax() {
        let logits = [0.0f32, 0.0, f32::NEG_INFINITY];
        assert!((token_prob(&logits, 0) - 0.5).abs() < 1e-6);
        assert_eq!(token_prob(&logits, 2), 0.0);
    }
}
