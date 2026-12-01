use std::cell::{Cell, RefCell};

use hearth_core::SamplerConfig;
use rand::{rngs::SmallRng, Rng, SeedableRng};

thread_local! {
    static RNG: RefCell<SmallRng> = RefCell::new(SmallRng::from_os_rng());
    /// The seed currently applied to `RNG`, so a seed is applied once instead
    /// of before every draw.
    static SEEDED_WITH: Cell<Option<u64>> = const { Cell::new(None) };
}

/// Forget the seed applied to this thread's RNG.
///
/// Call once at the start of a generation. The sampler seeds the RNG when it
/// sees a seed it has not applied yet, so with a fixed seed each generation
/// replays the same stream from its first draw — whereas reseeding on every
/// token reset the stream before drawing, which made every token use the same
/// random number and locked generation onto one quantile.
pub fn reset_seed() {
    SEEDED_WITH.with(|s| s.set(None));
}

fn softmax(logits: &mut [f32]) {
    let max_val = logits.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
    let sum: f32 = logits
        .iter_mut()
        .map(|v| {
            *v = (*v - max_val).exp();
            *v
        })
        .sum();
    if sum > 0.0 {
        for v in logits.iter_mut() {
            *v /= sum;
        }
    }
}

fn apply_repetition_penalty(logits: &mut [f32], past_tokens: &[u32], penalty: f32) {
    if (penalty - 1.0).abs() < 1e-6 {
        return;
    }
    for &token in past_tokens {
        let idx = token as usize;
        if idx < logits.len() {
            if logits[idx] > 0.0 {
                logits[idx] /= penalty;
            } else {
                logits[idx] *= penalty;
            }
        }
    }
}

fn apply_temperature(logits: &mut [f32], temperature: f32) {
    if temperature > 0.0 && (temperature - 1.0).abs() > 1e-6 {
        let inv_temp = 1.0 / temperature;
        for v in logits.iter_mut() {
            *v *= inv_temp;
        }
    }
}

fn apply_top_k(logits: &mut [f32], k: usize) {
    if k == 0 || k >= logits.len() {
        return;
    }
    let mut indexed: Vec<(usize, f32)> = logits.iter().copied().enumerate().collect();
    // Safety: 1 <= k < logits.len() is guaranteed by the guard above.
    // Index k - 1 holds the k-th largest value once partitioned, so pruning
    // everything strictly below it keeps exactly k tokens (ties keep a few
    // more, as usual). Selecting index k kept k + 1: top_k = 1 still left a
    // second token to draw from.
    let (_, threshold, _) = indexed.select_nth_unstable_by(k - 1, |(_, a), (_, b)| {
        b.partial_cmp(a).unwrap_or(std::cmp::Ordering::Equal)
    });
    let threshold_val = threshold.1;
    for v in logits.iter_mut() {
        if *v < threshold_val {
            *v = f32::NEG_INFINITY;
        }
    }
}

fn apply_top_p(probs: &mut [f32], p: f32) {
    if p >= 1.0 || p <= 0.0 {
        return;
    }
    let mut indices: Vec<usize> = (0..probs.len()).collect();
    indices.sort_by(|&a, &b| {
        probs[b]
            .partial_cmp(&probs[a])
            .unwrap_or(std::cmp::Ordering::Equal)
    });

    let mut cum_sum = 0.0;
    let mut cutoff_idx = indices.len();
    for (rank, &i) in indices.iter().enumerate() {
        cum_sum += probs[i];
        if cum_sum >= p {
            cutoff_idx = rank + 1;
            break;
        }
    }
    // Zero out everything outside the top-p nucleus
    for &i in &indices[cutoff_idx..] {
        probs[i] = 0.0;
    }
}

/// Min-P: keep the tokens whose probability is at least `min_p` times the
/// probability of the best token.
///
/// Runs on **probabilities**, after the softmax. Thresholding raw logits with
/// `max_logit * min_p` (the old form) compares two different scales, and it
/// fails catastrophically whenever the winning logit is zero or negative: the
/// threshold lands *above* the maximum, every token is pruned, the softmax is
/// all `-inf` so it produces NaNs, and the sampler falls through to id 0. On
/// the Ternary Bonsai 2.5 pack id 0 is `!`, which is how a 27B reply turned
/// into a wall of exclamation marks as soon as one turn's top logit dipped
/// below zero.
fn apply_min_p(probs: &mut [f32], min_p: f32) {
    if min_p <= 0.0 || min_p >= 1.0 {
        return;
    }
    // `f32::max` ignores NaN, so a NaN probability cannot win here.
    let max_prob = probs.iter().copied().fold(0.0f32, f32::max);
    if max_prob <= 0.0 {
        return;
    }
    let threshold = max_prob * min_p;
    for p in probs.iter_mut() {
        if *p < threshold {
            *p = 0.0;
        }
    }
}

/// Typical-P: keep the tokens whose surprisal (`-ln p`) sits closest to the
/// distribution's entropy, until they hold `typical_p` of the mass.
///
/// Runs on **probabilities**, after the softmax. The old form thresholded
/// logits whose surprisal measurement only makes sense as `-p * ln p`, and its
/// `-entropy * typical_p` cutoff was negative for every real entropy, so it
/// removed every token with a positive probability. Enabling the slider
/// erased the distribution.
fn apply_typical_p(probs: &mut [f32], typical_p: f32) {
    if typical_p <= 0.0 || typical_p >= 1.0 {
        return;
    }
    let entropy: f32 = probs
        .iter()
        .filter(|&&p| p > 0.0)
        .map(|&p| -p * p.ln())
        .sum();
    // Rank by distance from the entropy: |H + ln p| is the standard form.
    let mut ranked: Vec<(usize, f32)> = probs
        .iter()
        .enumerate()
        .filter(|(_, &p)| p > 0.0)
        .map(|(i, &p)| (i, (entropy + p.ln()).abs()))
        .collect();
    ranked.sort_by(|a, b| a.1.partial_cmp(&b.1).unwrap_or(std::cmp::Ordering::Equal));

    let mut cum = 0.0f32;
    let mut cutoff = ranked.len();
    for (rank, &(i, _)) in ranked.iter().enumerate() {
        cum += probs[i];
        if cum >= typical_p {
            cutoff = rank + 1;
            break;
        }
    }
    for &(i, _) in &ranked[cutoff..] {
        probs[i] = 0.0;
    }
}

fn sample_from_distribution(probs: &[f32]) -> u32 {
    let r = RNG.with(|rng| rng.borrow_mut().random::<f32>());
    let mut cum = 0.0f32;
    let mut best_id = 0usize;
    let mut best_prob = 0.0f32;
    for (i, &p) in probs.iter().enumerate() {
        if p > best_prob {
            best_prob = p;
            best_id = i;
        }
        cum += p;
        if r < cum {
            return i as u32;
        }
    }
    // Fallback: return argmax (handles float precision shortfall)
    best_id as u32
}

/// Sample a token from logits using the given config.
///
/// Order of operations (standard HuggingFace/llama.cpp order):
/// 1. Repetition penalty (on logits)
/// 2. Temperature scaling (on logits)
/// 3. Top-K filtering (on logits)
/// 4. Softmax → probabilities
/// 5. Top-P filtering (on probabilities)
/// 6. Min-P filtering (on probabilities)
/// 7. Typical-P filtering (on probabilities)
/// 8. Renormalize and sample
pub fn sample(logits: &mut [f32], config: &SamplerConfig, past_tokens: &[u32]) -> u32 {
    // Apply a non-zero seed once, not once per token: reseeding before every
    // draw threw away the draws already made in this generation.
    if config.seed != 0 && SEEDED_WITH.with(|s| s.get()) != Some(config.seed) {
        RNG.with(|rng| {
            *rng.borrow_mut() = SmallRng::seed_from_u64(config.seed);
        });
        SEEDED_WITH.with(|s| s.set(Some(config.seed)));
    }

    // 1. Repetition penalty (on logits)
    apply_repetition_penalty(logits, past_tokens, config.repeat_pen);

    // 2. Greedy shortcut
    if config.temperature == 0.0 {
        let argmax = logits
            .iter()
            .enumerate()
            .max_by(|(_, a), (_, b)| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal))
            .map(|(idx, _)| idx as u32)
            .unwrap_or(0);
        return argmax;
    }

    // 3. Temperature (on logits)
    apply_temperature(logits, config.temperature);

    // 4. Top-K on logits (before softmax — filters low-logit tokens to -inf)
    apply_top_k(logits, config.top_k);

    // 5. Softmax → probabilities
    softmax(logits);

    // 6. Top-P nucleus filtering (must run on probabilities that sum to 1)
    apply_top_p(logits, config.top_p);

    // 7. Min-P and Typical-P, also on probabilities
    apply_min_p(logits, config.min_p);
    if config.typical_p > 0.0 {
        apply_typical_p(logits, config.typical_p);
    }

    // 8. Re-normalize after any filtering that zeroed tokens
    let sum: f32 = logits.iter().sum();
    if sum > 0.0 {
        for v in logits.iter_mut() {
            *v /= sum;
        }
    }

    // 9. Sample
    sample_from_distribution(logits)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_greedy_argmax() {
        let mut logits = vec![-1.0, -2.0, 5.0, 0.5];
        let config = SamplerConfig {
            temperature: 0.0,
            ..Default::default()
        };
        let token = sample(&mut logits, &config, &[]);
        assert_eq!(token, 2);
    }

    #[test]
    fn test_temperature_zero_equiv_greedy() {
        let mut logits = vec![0.1, 0.2, 0.7, 0.05];
        let config = SamplerConfig {
            temperature: 0.0,
            ..Default::default()
        };
        let token = sample(&mut logits, &config, &[]);
        assert_eq!(token, 2);
    }

    #[test]
    fn test_sample_with_temperature() {
        let mut logits = vec![0.1, 0.2, 0.7, 0.05];
        let config = SamplerConfig {
            temperature: 0.7,
            top_k: 40,
            top_p: 0.9,
            repeat_pen: 1.0,
            ..Default::default()
        };
        let token = sample(&mut logits, &config, &[]);
        assert!(token < 4);
    }

    #[test]
    fn test_repetition_penalty() {
        let mut logits = vec![10.0, 5.0, 3.0];
        let config = SamplerConfig {
            temperature: 1.0,
            repeat_pen: 2.0,
            ..Default::default()
        };
        let token = sample(&mut logits, &config, &[0]);
        assert!(token < 3);
    }

    /// Regression: min-p used to threshold *logits* against `max_logit *
    /// min_p`. With every logit at or below zero, that threshold is larger
    /// than the maximum, so every token was pruned, the softmax produced NaNs
    /// and the sampler returned id 0 -- `!` in the Ternary Bonsai 2.5 vocab,
    /// which is what the 27B emitted turn after turn once its top logit went
    /// negative.
    #[test]
    fn negative_logits_keep_the_best_token() {
        let config = SamplerConfig {
            temperature: 1.0,
            top_k: 20,
            top_p: 0.95,
            min_p: 0.05,
            typical_p: 0.0,
            repeat_pen: 1.0,
            seed: 0,
        };
        let mut logits = vec![-12.0, -0.5, -13.0, -9.0];
        assert_eq!(
            sample(&mut logits, &config, &[]),
            1,
            "a negative top logit must not empty the distribution"
        );
    }

    #[test]
    fn min_p_filters_probabilities_not_logits() {
        let mut probs = vec![0.9, 0.05, 0.04, 0.01];
        apply_min_p(&mut probs, 0.1);
        assert_eq!(probs, vec![0.9, 0.0, 0.0, 0.0]);
    }

    #[test]
    fn min_p_never_empties_a_flat_distribution() {
        // Every probability is below the cutoff except the maximum, and the
        // maximum survives however small it is.
        let mut probs = vec![0.001, 0.0005, 0.0002];
        apply_min_p(&mut probs, 0.99);
        assert!(probs[0] > 0.0, "the best token must always survive min-p");
    }

    /// Regression: the old typical-p cutoff (`-entropy * typical_p`) was
    /// negative for every real entropy, so it zeroed every token and the
    /// sampler returned id 0.
    #[test]
    fn typical_p_keeps_the_typical_nucleus() {
        let mut probs = vec![0.4, 0.3, 0.2, 0.1];
        apply_typical_p(&mut probs, 0.5);
        let kept = probs.iter().filter(|p| **p > 0.0).count();
        assert!(kept > 0, "typical-p must never erase the distribution");
        assert!(kept < 4, "typical-p must actually filter");
        // The two tokens nearest the entropy (0.3 then 0.2) are the nucleus.
        assert!(probs[1] > 0.0 && probs[2] > 0.0);
        assert_eq!(probs[3], 0.0);
    }

    #[test]
    fn test_seeded_reproducibility() {
        let mut logits_a = vec![0.1, 0.2, 0.7, 0.05];
        let mut logits_b = vec![0.1, 0.2, 0.7, 0.05];
        let config = SamplerConfig {
            temperature: 1.0,
            seed: 42,
            ..Default::default()
        };
        // Each generation starts its own stream, so the first draw of two
        // generations with the same seed is the same token.
        reset_seed();
        let a = sample(&mut logits_a, &config, &[]);
        reset_seed();
        let b = sample(&mut logits_b, &config, &[]);
        assert_eq!(a, b, "Same seed should produce same token");
    }

    /// Regression: a fixed seed was applied before every draw, so each token
    /// sampled the same uniform and generation locked onto one quantile.
    #[test]
    fn a_seed_advances_the_stream_between_tokens() {
        let config = SamplerConfig {
            temperature: 1.0,
            top_k: 4,
            top_p: 1.0,
            min_p: 0.0,
            typical_p: 0.0,
            repeat_pen: 1.0,
            seed: 42,
        };
        reset_seed();
        let draws: Vec<u32> = (0..64)
            .map(|_| sample(&mut [0.0, 0.0, 0.0, 0.0], &config, &[]))
            .collect();
        let distinct: std::collections::HashSet<&u32> = draws.iter().collect();
        assert!(distinct.len() > 1, "seeded draws froze: {:?}", draws);
    }

    /// top_k = 1 means "the best token only"; the old boundary kept two.
    #[test]
    fn top_k_one_keeps_a_single_token() {
        let mut logits = vec![3.0, 2.0, 1.0, 0.0];
        apply_top_k(&mut logits, 1);
        assert_eq!(logits.iter().filter(|v| v.is_finite()).count(), 1);
        assert!(logits[0].is_finite(), "the best token must survive");
    }
}
