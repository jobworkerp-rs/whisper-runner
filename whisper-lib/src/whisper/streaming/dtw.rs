// Dynamic Time Warping for word-level timestamp alignment.
// Ported from Python whisper timing.py dtw_cpu() + backtrace().

use candle_transformers::models::whisper::{HOP_LENGTH, SAMPLE_RATE};

/// Frame duration in seconds for Whisper mel spectrogram.
pub const FRAME_DURATION_SEC: f64 = HOP_LENGTH as f64 / SAMPLE_RATE as f64;

/// DTW on a 2D cost matrix. Returns (text_indices, time_indices) alignment path.
/// The path traces the optimal warping from top-left to bottom-right of the cost matrix.
pub fn dtw(cost_matrix: &[Vec<f32>]) -> (Vec<usize>, Vec<usize>) {
    let n = cost_matrix.len();
    if n == 0 {
        return (vec![], vec![]);
    }
    let m = cost_matrix[0].len();
    if m == 0 {
        return (vec![], vec![]);
    }
    // All rows must have the same column count
    debug_assert!(
        cost_matrix.iter().all(|row| row.len() == m),
        "cost_matrix rows have inconsistent column counts"
    );

    // Accumulated cost matrix
    let mut output = vec![vec![f32::INFINITY; m + 1]; n + 1];
    output[0][0] = 0.0;

    for j in 1..=n {
        for i in 1..=m {
            let best_prev = output[j - 1][i - 1]
                .min(output[j - 1][i])
                .min(output[j][i - 1]);
            output[j][i] = cost_matrix[j - 1][i - 1] + best_prev;
        }
    }

    // Backtrace from bottom-right to top-left
    let mut text_indices = Vec::new();
    let mut time_indices = Vec::new();
    let mut j = n;
    let mut i = m;

    while j > 0 && i > 0 {
        text_indices.push(j - 1);
        time_indices.push(i - 1);

        let diag = output[j - 1][i - 1];
        let left = output[j][i - 1];
        let up = output[j - 1][i];

        if diag <= left && diag <= up {
            j -= 1;
            i -= 1;
        } else if up <= left {
            j -= 1;
        } else {
            i -= 1;
        }
    }

    text_indices.reverse();
    time_indices.reverse();
    (text_indices, time_indices)
}

/// Convert a DTW alignment path into per-token (start, end) timestamps.
///
/// Given the path from `dtw()`, computes the time range for each of `n_tokens` tokens.
/// `time_offset` is the absolute time of frame 0. `n_frames` is the total frame count.
///
/// For each token, start = first frame assigned by DTW, end = last frame + 1.
/// Tokens not present in the path inherit boundaries from their neighbors.
pub fn dtw_path_to_timestamps(
    text_indices: &[usize],
    time_indices: &[usize],
    n_tokens: usize,
    n_frames: usize,
    time_offset: f64,
) -> Vec<(f64, f64)> {
    if n_tokens == 0 || text_indices.is_empty() {
        return Vec::new();
    }

    // Collect first/last frame for each token from the DTW path
    let mut first_frame = vec![usize::MAX; n_tokens];
    let mut last_frame = vec![0usize; n_tokens];

    for (&ti, &fi) in text_indices.iter().zip(time_indices.iter()) {
        if ti < n_tokens {
            if fi < first_frame[ti] {
                first_frame[ti] = fi;
            }
            if fi >= last_frame[ti] {
                last_frame[ti] = fi;
            }
        }
    }

    // Fill in tokens not covered by the path: inherit from neighbors
    // Forward pass: propagate from previous token's end
    for ti in 0..n_tokens {
        if first_frame[ti] == usize::MAX {
            // Not in path — use previous token's end + 1 as start
            if ti > 0 && first_frame[ti - 1] != usize::MAX {
                let prev_end = last_frame[ti - 1] + 1;
                first_frame[ti] = prev_end.min(n_frames.saturating_sub(1));
                last_frame[ti] = first_frame[ti];
            } else {
                first_frame[ti] = 0;
                last_frame[ti] = 0;
            }
        }
    }

    (0..n_tokens)
        .map(|ti| {
            let start = time_offset + first_frame[ti] as f64 * FRAME_DURATION_SEC;
            let end = time_offset + (last_frame[ti] + 1) as f64 * FRAME_DURATION_SEC;
            (start, end)
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_dtw_identity() {
        // Diagonal cost matrix: cheapest path should follow the diagonal
        let cost = vec![
            vec![0.0, 1.0, 1.0],
            vec![1.0, 0.0, 1.0],
            vec![1.0, 1.0, 0.0],
        ];
        let (text_idx, time_idx) = dtw(&cost);
        assert_eq!(text_idx, vec![0, 1, 2]);
        assert_eq!(time_idx, vec![0, 1, 2]);
    }

    #[test]
    fn test_dtw_empty() {
        let (t, f) = dtw(&[]);
        assert!(t.is_empty());
        assert!(f.is_empty());
    }

    #[test]
    fn test_dtw_single_element() {
        let cost = vec![vec![5.0]];
        let (text_idx, time_idx) = dtw(&cost);
        assert_eq!(text_idx, vec![0]);
        assert_eq!(time_idx, vec![0]);
    }

    #[test]
    fn test_dtw_rectangular() {
        // 2 tokens, 4 frames: tokens should map to frames
        let cost = vec![vec![0.0, 0.1, 1.0, 1.0], vec![1.0, 1.0, 0.1, 0.0]];
        let (text_idx, time_idx) = dtw(&cost);
        // Path should go through both tokens
        assert!(!text_idx.is_empty());
        assert_eq!(text_idx.len(), time_idx.len());
        // First element should be token 0, last should be token 1
        assert_eq!(*text_idx.first().unwrap(), 0);
        assert_eq!(*text_idx.last().unwrap(), 1);
    }

    // --- dtw_path_to_timestamps tests ---

    #[test]
    fn test_path_to_timestamps_basic() {
        // 3 tokens, 6 frames, diagonal-ish path
        // token 0 → frames 0,1; token 1 → frames 2,3; token 2 → frames 4,5
        let text_idx = vec![0, 0, 1, 1, 2, 2];
        let time_idx = vec![0, 1, 2, 3, 4, 5];
        let ts = dtw_path_to_timestamps(&text_idx, &time_idx, 3, 6, 0.0);
        assert_eq!(ts.len(), 3);
        // Token 0: start=frame0, end=frame2 (last_frame=1, +1)
        assert!((ts[0].0 - 0.0).abs() < 1e-6);
        assert!((ts[0].1 - 2.0 * FRAME_DURATION_SEC).abs() < 1e-6);
        // Token 1: start=frame2, end=frame4
        assert!((ts[1].0 - 2.0 * FRAME_DURATION_SEC).abs() < 1e-6);
        assert!((ts[1].1 - 4.0 * FRAME_DURATION_SEC).abs() < 1e-6);
        // Token 2: start=frame4, end=frame6
        assert!((ts[2].0 - 4.0 * FRAME_DURATION_SEC).abs() < 1e-6);
        assert!((ts[2].1 - 6.0 * FRAME_DURATION_SEC).abs() < 1e-6);
    }

    #[test]
    fn test_path_to_timestamps_with_offset() {
        // time_offset shifts all timestamps
        let text_idx = vec![0, 1];
        let time_idx = vec![0, 1];
        let offset = 5.0;
        let ts = dtw_path_to_timestamps(&text_idx, &time_idx, 2, 2, offset);
        assert_eq!(ts.len(), 2);
        assert!((ts[0].0 - offset).abs() < 1e-6);
        assert!((ts[1].0 - (offset + FRAME_DURATION_SEC)).abs() < 1e-6);
    }

    #[test]
    fn test_path_to_timestamps_monotonic() {
        // Timestamps should be monotonically non-decreasing
        let text_idx = vec![0, 0, 0, 1, 2, 2, 3];
        let time_idx = vec![0, 1, 2, 3, 4, 5, 6];
        let ts = dtw_path_to_timestamps(&text_idx, &time_idx, 4, 7, 0.0);
        for w in ts.windows(2) {
            assert!(w[0].0 <= w[1].0, "start not monotonic: {:?}", ts);
            assert!(w[0].1 <= w[1].1, "end not monotonic: {:?}", ts);
        }
    }

    #[test]
    fn test_path_to_timestamps_no_gaps() {
        // Each token's start should be <= previous token's end (no time gap between tokens)
        let text_idx = vec![0, 1, 1, 2];
        let time_idx = vec![0, 1, 2, 3];
        let ts = dtw_path_to_timestamps(&text_idx, &time_idx, 3, 4, 0.0);
        for i in 1..ts.len() {
            assert!(
                ts[i].0 <= ts[i - 1].1 + 1e-9,
                "gap between token {} end={} and token {} start={}",
                i - 1,
                ts[i - 1].1,
                i,
                ts[i].0,
            );
        }
    }

    #[test]
    fn test_path_to_timestamps_empty() {
        let ts = dtw_path_to_timestamps(&[], &[], 0, 0, 0.0);
        assert!(ts.is_empty());
        let ts = dtw_path_to_timestamps(&[], &[], 3, 10, 0.0);
        assert!(ts.is_empty());
    }

    #[test]
    fn test_path_to_timestamps_token_not_in_path() {
        // Token 1 is skipped in the path — should inherit from neighbors
        let text_idx = vec![0, 0, 2, 2];
        let time_idx = vec![0, 1, 4, 5];
        let ts = dtw_path_to_timestamps(&text_idx, &time_idx, 3, 6, 0.0);
        assert_eq!(ts.len(), 3);
        // Token 1 should get start from token 0's end
        assert!(
            ts[1].0 >= ts[0].1 - 1e-9,
            "skipped token should start at/after previous end"
        );
        assert!(
            ts[1].1 <= ts[2].0 + 1e-9,
            "skipped token should end at/before next start"
        );
    }

    #[test]
    #[allow(clippy::needless_range_loop)]
    fn test_path_to_timestamps_end_to_end_with_dtw() {
        // Full pipeline: attention matrix → DTW → timestamps
        // 3 tokens attending to different frame regions in 10 frames
        let mut attn: Vec<Vec<f32>> = vec![vec![0.01; 10]; 3];
        // Token 0 attends to frames 0-2
        for f in 0..3 {
            attn[0][f] = 0.8;
        }
        // Token 1 attends to frames 3-5
        for f in 3..6 {
            attn[1][f] = 0.8;
        }
        // Token 2 attends to frames 6-9
        for f in 6..10 {
            attn[2][f] = 0.8;
        }

        let neg: Vec<Vec<f32>> = attn
            .iter()
            .map(|r| r.iter().map(|v| -v).collect())
            .collect();
        let (text_idx, time_idx) = dtw(&neg);
        let ts = dtw_path_to_timestamps(&text_idx, &time_idx, 3, 10, 0.0);

        assert_eq!(ts.len(), 3);
        // Token 0 should start near frame 0
        assert!(ts[0].0 < 1.0 * FRAME_DURATION_SEC);
        // Token 1 should start around frame 3
        assert!(ts[1].0 >= 2.0 * FRAME_DURATION_SEC);
        assert!(ts[1].0 <= 4.0 * FRAME_DURATION_SEC);
        // Token 2 should start around frame 6
        assert!(ts[2].0 >= 5.0 * FRAME_DURATION_SEC);
        // All monotonic
        for w in ts.windows(2) {
            assert!(w[0].0 <= w[1].0);
        }
    }

    // --- dtw() tests ---

    #[test]
    fn test_dtw_negated_matrix() {
        // Simulates actual usage: negate attention weights so high attention = low cost
        let attn: Vec<Vec<f32>> = vec![
            vec![0.8, 0.1, 0.1],
            vec![0.1, 0.7, 0.2],
            vec![0.1, 0.2, 0.7],
        ];
        let cost: Vec<Vec<f32>> = attn
            .iter()
            .map(|row| row.iter().map(|v| -v).collect())
            .collect();
        let (text_idx, time_idx) = dtw(&cost);
        // Path covers all tokens and frames; each token should appear
        assert!(!text_idx.is_empty());
        assert_eq!(text_idx.len(), time_idx.len());
        assert_eq!(*text_idx.first().unwrap(), 0);
        assert_eq!(*text_idx.last().unwrap(), 2);
        // Monotonic: both indices are non-decreasing
        for w in text_idx.windows(2) {
            assert!(w[0] <= w[1]);
        }
        for w in time_idx.windows(2) {
            assert!(w[0] <= w[1]);
        }
    }
}
