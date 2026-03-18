// Hypothesis buffer for streaming Whisper: manages committed/tentative text separation.
// Faithfully ported from WhisperLiveKit's HypothesisBuffer (online_asr.py).

/// A single token with optional confidence (logprob-derived).
#[derive(Debug, Clone, PartialEq)]
pub struct StreamingToken {
    pub token_id: u32,
    pub text: String,
    pub confidence: f32,
    pub start: f64,
    pub end: f64,
}

/// Manages committed vs tentative tokens using longest-common-prefix (LCP) matching
/// between consecutive decoder outputs.
///
/// Mirrors Python's HypothesisBuffer exactly:
/// - `insert()` stores new tokens (with n-gram dedup against committed), no prefix prepend
/// - `flush()` consumes new/buffer from the front by token_id match, returns newly committed
/// - `buffer` holds the unconsumed tail of `new` after flush (tentative tokens)
pub struct HypothesisBuffer {
    /// Tokens confirmed via LCP matching (still in buffer, not yet trimmed)
    committed_in_buffer: Vec<StreamingToken>,
    /// Previous decoder output's unconsumed tail (tentative)
    buffer: Vec<StreamingToken>,
    /// Current decoder output (set by insert, consumed by flush)
    new: Vec<StreamingToken>,
    /// End time of the last committed token for time-based filtering
    last_committed_time: f64,
}

impl HypothesisBuffer {
    pub fn new() -> Self {
        Self {
            committed_in_buffer: Vec::new(),
            buffer: Vec::new(),
            new: Vec::new(),
            last_committed_time: 0.0,
        }
    }

    /// Insert a new set of tokens from the latest decoder run.
    /// Uses DTW time-based filtering when timestamps are available,
    /// otherwise falls back to token_id-based prefix stripping.
    /// The two strategies are mutually exclusive to avoid double-stripping.
    pub fn insert(&mut self, tokens: Vec<StreamingToken>) {
        if tokens.is_empty() {
            self.new = Vec::new();
            return;
        }

        let has_timestamps = tokens.iter().any(|t| t.start > 0.0 || t.end > 0.0);

        if has_timestamps && self.last_committed_time > 0.0 {
            // DTW timestamps available: time-trim only, skip token_id strip.
            // Python-compatible: filter by t.start with 0.1s margin to ensure
            // already-committed tokens are excluded even with DTW timestamp jitter.
            // Wider margin to absorb DTW timestamp jitter across streaming rounds,
            // especially for short Japanese tokens where 0.1s is insufficient.
            let margin = 0.5;
            let cut = tokens
                .iter()
                .position(|t| t.start > self.last_committed_time - margin);
            self.new = match cut {
                Some(idx) => {
                    if idx > 0 {
                        tracing::debug!(
                            "time-trim: last_committed_time={:.3}, trimming {} prefix tokens",
                            self.last_committed_time,
                            idx,
                        );
                    }
                    tokens[idx..].to_vec()
                }
                None => {
                    tracing::debug!(
                        "time-trim: all {} tokens within committed time {:.3}",
                        tokens.len(),
                        self.last_committed_time,
                    );
                    Vec::new()
                }
            };

            // n-gram safety net (Python's insert() dedup): compare committed_in_buffer
            // tail vs new head using TEXT (not token_id) — same text may get different
            // token_ids after audio trim, so text comparison is essential.
            if !self.new.is_empty() && !self.committed_in_buffer.is_empty() {
                let cn = self.committed_in_buffer.len();
                let nn = self.new.len();
                let max_ngram = cn.min(nn).min(5);
                let mut strip_count = 0;
                for i in 1..=max_ngram {
                    let committed_tail: String = self.committed_in_buffer[cn - i..]
                        .iter()
                        .map(|t| t.text.as_str())
                        .collect::<Vec<_>>()
                        .join(" ");
                    let new_head: String = self.new[..i]
                        .iter()
                        .map(|t| t.text.as_str())
                        .collect::<Vec<_>>()
                        .join(" ");
                    if committed_tail == new_head {
                        strip_count = i;
                        break; // Python-compatible: use first match, not largest
                    }
                }
                if strip_count > 0 {
                    tracing::debug!(
                        "n-gram safety: stripping {} overlapping tokens after time-trim",
                        strip_count,
                    );
                    self.new = self.new[strip_count..].to_vec();
                }
            }
        } else if !self.committed_in_buffer.is_empty() {
            // No timestamps: fallback to token_id-based prefix strip
            self.new = strip_committed_prefix(&self.committed_in_buffer, &tokens);
        } else {
            self.new = tokens;
        }
    }

    /// Flush: LCP matching only (backward-compatible wrapper).
    pub fn flush(&mut self) -> Vec<StreamingToken> {
        self.flush_lcp()
    }

    /// LCP matching: compare new vs buffer using sequential text match from the front.
    /// Returns the newly committed tokens (caller should accumulate externally).
    ///
    /// This matches Python's flush() exactly:
    /// - Walk new and buffer from front; while texts match, commit from new
    /// - On mismatch or buffer exhaustion, stop
    /// - Remaining new becomes next buffer
    fn flush_lcp(&mut self) -> Vec<StreamingToken> {
        let mut committed: Vec<StreamingToken> = Vec::new();

        while !self.new.is_empty() {
            if self.buffer.is_empty() {
                break;
            }
            if self.new[0].text == self.buffer[0].text {
                let token = self.new.remove(0);
                self.last_committed_time = token.end;
                committed.push(token);
                self.buffer.remove(0);
            } else {
                break;
            }
        }

        // new's remainder becomes next buffer (tentative)
        std::mem::swap(&mut self.buffer, &mut self.new);
        self.new.clear();

        self.committed_in_buffer.extend(committed.clone());
        committed
    }

    /// LCP matching + confidence-based early commit in a single loop (Python-compatible).
    ///
    /// Mirrors Python's flush() with confidence_validation=True:
    /// each iteration checks confidence FIRST (commits without LCP match),
    /// then falls back to LCP text matching. This ensures high-confidence tokens
    /// like "!" are rescued even when buffer text doesn't match.
    ///
    /// Confidence commit is only active after LCP has confirmed at least one token
    /// (committed_in_buffer non-empty). During the warm-up phase the decoder output
    /// fluctuates heavily, so committing by confidence alone produces garbage fragments.
    pub fn flush_with_confidence(&mut self, threshold: Option<f32>) -> Vec<StreamingToken> {
        let mut committed: Vec<StreamingToken> = Vec::new();
        // Activate confidence commit only after LCP has built up trust
        let use_confidence = threshold.is_some() && !self.committed_in_buffer.is_empty();

        while !self.new.is_empty() {
            // Step 1: confidence validation (only after warm-up)
            // High-confidence tokens commit unconditionally, popping stale buffer head.
            if use_confidence {
                let thresh = threshold.unwrap();
                if self.new[0].confidence >= thresh {
                    let token = self.new.remove(0);
                    self.last_committed_time = token.end;
                    committed.push(token);
                    if !self.buffer.is_empty() {
                        self.buffer.remove(0);
                    }
                    continue;
                }
            }

            // Step 2: buffer empty → stop
            if self.buffer.is_empty() {
                break;
            }

            // Step 3: LCP text match → commit
            if self.new[0].text == self.buffer[0].text {
                let token = self.new.remove(0);
                self.last_committed_time = token.end;
                committed.push(token);
                self.buffer.remove(0);
            } else {
                // Step 4: mismatch → stop
                break;
            }
        }

        // new remainder becomes next buffer (tentative)
        std::mem::swap(&mut self.buffer, &mut self.new);
        self.new.clear();

        self.committed_in_buffer.extend(committed.clone());
        committed
    }

    /// Discard current decode result without affecting buffer state.
    /// Keeps the previous tentative (buffer) intact for next-round LCP.
    pub fn discard_new(&mut self) {
        self.new.clear();
    }

    /// Flush all: commit everything in buffer (used at end of stream).
    /// Returns the newly committed tokens.
    pub fn flush_all(&mut self) -> Vec<StreamingToken> {
        // Use new if available, otherwise buffer
        let source = if !self.new.is_empty() {
            std::mem::take(&mut self.new)
        } else {
            std::mem::take(&mut self.buffer)
        };

        if let Some(last) = source.last() {
            self.last_committed_time = last.end;
        }
        self.committed_in_buffer.extend(source.clone());
        self.buffer = self.committed_in_buffer.clone();
        self.new.clear();

        source
    }

    /// Trim committed tokens that ended before `time` (Python's pop_committed(time)).
    /// This is called during buffer trimming to prevent unbounded growth.
    pub fn trim_committed_before(&mut self, time: f64) {
        let min_keep = 20;
        let total = self.committed_in_buffer.len();
        if total <= min_keep {
            return;
        }
        let trimmable = total - min_keep;
        let mut removed = 0;
        self.committed_in_buffer.retain(|t| {
            if removed >= trimmable {
                return true;
            }
            if t.end != 0.0 && t.end < time {
                removed += 1;
                false
            } else {
                true
            }
        });
    }

    /// Remove tentative tokens (buffer/new) that ended before `time`.
    /// Preserves tokens still relevant to the current audio window.
    pub fn trim_tentative_before(&mut self, time: f64) {
        self.buffer.retain(|t| t.end == 0.0 || t.end > time);
        self.new.retain(|t| t.end == 0.0 || t.end > time);
    }

    /// Get the current tentative (uncommitted) text from buffer.
    pub fn get_tentative(&self) -> &[StreamingToken] {
        &self.buffer
    }

    /// Get all committed tokens still in buffer (for context_tokens construction).
    pub fn get_committed(&self) -> &[StreamingToken] {
        &self.committed_in_buffer
    }

    /// Clear only tentative state (buffer/new) after audio trim.
    /// Preserves committed_in_buffer for n-gram safety dedup and
    /// last_committed_time for time-based filtering.
    pub fn clear_tentative(&mut self) {
        self.buffer.clear();
        self.new.clear();
    }

    /// Reset LCP matching state after buffer trim (same session continues).
    /// Preserves last_committed_time so time-based filtering still works.
    pub fn reset_matching(&mut self) {
        self.committed_in_buffer.clear();
        self.buffer.clear();
        self.new.clear();
    }

    /// Reset all state but preserve last_committed_time at a given offset.
    /// Used for stalling recovery (Python's init(offset=current_time)).
    pub fn reset_with_time(&mut self, committed_time: f64) {
        self.committed_in_buffer.clear();
        self.buffer.clear();
        self.new.clear();
        self.last_committed_time = committed_time;
    }

    /// Full reset for a new streaming session.
    pub fn reset(&mut self) {
        self.reset_matching();
        self.last_committed_time = 0.0;
    }
}

impl Default for HypothesisBuffer {
    fn default() -> Self {
        Self::new()
    }
}

/// Strip the committed prefix from new decoder output tokens.
///
/// The decoder re-produces the full audio buffer content each call, so the output
/// typically contains tokens already committed. This function finds and removes
/// that overlap by searching for where committed tokens appear in new_tokens.
///
/// Strategies (tried in order):
/// 1. Full prefix match: committed is a prefix of new_tokens
/// 2. Anchor search: find the last few committed tokens somewhere in new_tokens,
///    return everything after that anchor point
fn strip_committed_prefix(
    committed: &[StreamingToken],
    new_tokens: &[StreamingToken],
) -> Vec<StreamingToken> {
    if committed.is_empty() || new_tokens.is_empty() {
        return new_tokens.to_vec();
    }

    // Strategy 1: Check if committed is a prefix of new_tokens
    let prefix_match_len = committed
        .iter()
        .zip(new_tokens.iter())
        .take_while(|(c, n)| c.token_id == n.token_id)
        .count();

    if prefix_match_len == committed.len() {
        return new_tokens[prefix_match_len..].to_vec();
    }

    // Strategy 2: Search for an anchor — the last N tokens of committed found
    // somewhere in new_tokens. Try longest anchor first for precision.
    let max_anchor = committed.len().min(8);
    for anchor_len in (2..=max_anchor).rev() {
        let anchor: Vec<u32> = committed[committed.len() - anchor_len..]
            .iter()
            .map(|t| t.token_id)
            .collect();

        // Search for this anchor in new_tokens
        for i in 0..new_tokens.len() {
            if i + anchor_len > new_tokens.len() {
                break;
            }
            let matches = new_tokens[i..i + anchor_len]
                .iter()
                .zip(anchor.iter())
                .all(|(t, &id)| t.token_id == id);
            if matches {
                tracing::debug!(
                    "insert: anchor match (len={}) at position {}, stripping {} tokens",
                    anchor_len,
                    i,
                    i + anchor_len,
                );
                return new_tokens[i + anchor_len..].to_vec();
            }
        }
    }

    // Strategy 3: Single-token anchor — match just the last committed token
    let last_id = committed.last().unwrap().token_id;
    for (i, t) in new_tokens.iter().enumerate() {
        if t.token_id == last_id {
            return new_tokens[i + 1..].to_vec();
        }
    }

    // No overlap found — return all tokens as-is
    new_tokens.to_vec()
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
    fn test_lcp_matching() {
        let mut buf = HypothesisBuffer::new();

        // First pass: insert [A, B, C], flush → buffer becomes [A, B, C], nothing committed
        buf.insert(vec![tok(1, "A"), tok(2, "B"), tok(3, "C")]);
        let committed = buf.flush();
        assert!(committed.is_empty()); // no previous buffer to compare

        // Second pass: insert [A, B, D] → new=[A,B,D], buffer=[A,B,C]
        // LCP match: A, B match → committed. D vs C mismatch → stop
        buf.insert(vec![tok(1, "A"), tok(2, "B"), tok(4, "D")]);
        let committed = buf.flush();
        assert_eq!(committed.len(), 2);
        assert_eq!(committed[0].text, "A");
        assert_eq!(committed[1].text, "B");
        // buffer is now [D] (tentative)

        // Third pass: insert [D, E] → new=[D,E], buffer=[D]
        // D matches → committed. buffer exhausted → stop
        buf.insert(vec![tok(4, "D"), tok(5, "E")]);
        let committed = buf.flush();
        assert_eq!(committed.len(), 1);
        assert_eq!(committed[0].text, "D");
        // buffer is now [E]
    }

    #[test]
    fn test_flush_all() {
        let mut buf = HypothesisBuffer::new();
        buf.insert(vec![tok(1, "A"), tok(2, "B"), tok(3, "C")]);
        buf.flush(); // buffer = [A, B, C]
        buf.insert(vec![tok(1, "A"), tok(2, "B"), tok(3, "C")]);
        let all = buf.flush_all();
        assert_eq!(all.len(), 3);
    }

    #[test]
    fn test_tentative() {
        let mut buf = HypothesisBuffer::new();
        buf.insert(vec![tok(1, "A"), tok(2, "B"), tok(3, "C")]);
        buf.flush();
        buf.insert(vec![tok(1, "A"), tok(2, "B"), tok(4, "D")]);
        buf.flush();
        // buffer is now [D] (tentative)
        let tentative = buf.get_tentative();
        assert_eq!(tentative.len(), 1);
        assert_eq!(tentative[0].text, "D");
    }

    #[test]
    fn test_ngram_dedup() {
        let mut buf = HypothesisBuffer::new();

        // Commit [A, B] via two rounds
        buf.insert(vec![tok(1, "A"), tok(2, "B"), tok(3, "C")]);
        buf.flush();
        buf.insert(vec![tok(1, "A"), tok(2, "B"), tok(3, "C")]);
        let committed = buf.flush();
        // A, B, C all committed; buffer is now empty
        assert_eq!(committed.len(), 3);

        // New tokens start with B which overlaps committed tail
        // n-gram dedup should remove the overlap
        buf.insert(vec![tok(2, "B"), tok(3, "C"), tok(4, "D")]);
        // After dedup: new should be [D] (B,C stripped as they match committed tail)
        // But actually checking largest ngram: committed ends [A,B,C], new starts [B,C,D]
        // i=1: committed[-1:]=[C] vs new[:1]=[B] → no match
        // i=2: committed[-2:]=[B,C] vs new[:2]=[B,C] → match! strip 2 → new=[D]
        buf.flush(); // buffer was empty, so nothing committed. buffer becomes [D]

        buf.insert(vec![tok(4, "D"), tok(5, "E")]);
        let committed = buf.flush();
        assert_eq!(committed.len(), 1);
        assert_eq!(committed[0].text, "D");
    }

    #[test]
    fn test_trim_committed_before() {
        let mut buf = HypothesisBuffer::new();
        // Need > min_keep(20) tokens to test trimming
        let tokens: Vec<StreamingToken> = (0..25)
            .map(|i| tok_timed(i as u32, &format!("T{}", i), i as f64, (i + 1) as f64))
            .collect();
        buf.insert(tokens.clone());
        buf.flush();
        buf.insert(tokens);
        buf.flush(); // All 25 committed

        buf.trim_committed_before(10.5);
        // 25 total, min_keep=20, trimmable=5
        // Tokens T0..T9 have end < 10.5 (end = 1..10), but only 5 trimmable
        // So T0..T4 removed, T5..T24 remain (20 tokens)
        assert_eq!(buf.committed_in_buffer.len(), 20);
        assert_eq!(buf.committed_in_buffer[0].text, "T5");
    }

    #[test]
    fn test_trim_committed_before_min_keep_guard() {
        let mut buf = HypothesisBuffer::new();
        // Only 3 tokens — below min_keep(20), so nothing should be trimmed
        buf.insert(vec![
            tok_timed(1, "A", 0.0, 1.0),
            tok_timed(2, "B", 1.0, 2.0),
            tok_timed(3, "C", 2.0, 3.0),
        ]);
        buf.flush();
        buf.insert(vec![
            tok_timed(1, "A", 0.0, 1.0),
            tok_timed(2, "B", 1.0, 2.0),
            tok_timed(3, "C", 2.0, 3.0),
        ]);
        buf.flush();

        buf.trim_committed_before(1.5);
        assert_eq!(
            buf.committed_in_buffer.len(),
            3,
            "min_keep should prevent trimming small buffers"
        );
    }

    #[test]
    fn test_reset() {
        let mut buf = HypothesisBuffer::new();
        buf.insert(vec![tok(1, "A")]);
        buf.flush_all();
        assert!(!buf.get_committed().is_empty());
        buf.reset();
        assert!(buf.get_committed().is_empty());
        assert!(buf.get_tentative().is_empty());
    }

    #[test]
    fn test_sequential_commits_accumulate() {
        let mut buf = HypothesisBuffer::new();

        // Round 1: [A, B, C] → buffer
        buf.insert(vec![tok(1, "A"), tok(2, "B"), tok(3, "C")]);
        buf.flush();

        // Round 2: [A, B, C, D] → A,B,C match → committed, buffer=[D]
        buf.insert(vec![tok(1, "A"), tok(2, "B"), tok(3, "C"), tok(4, "D")]);
        let c1 = buf.flush();
        assert_eq!(c1.len(), 3);

        // Round 3: [D, E, F] → D matches → committed, buffer=[E,F]
        buf.insert(vec![tok(4, "D"), tok(5, "E"), tok(6, "F")]);
        let c2 = buf.flush();
        assert_eq!(c2.len(), 1);
        assert_eq!(c2[0].text, "D");

        // committed_in_buffer should have all 4
        assert_eq!(buf.get_committed().len(), 4);
    }

    // --- Time-based filtering tests (DTW timestamps) ---

    #[test]
    fn test_time_filter_skips_committed_prefix() {
        // Simulates streaming: decoder re-produces entire buffer each call,
        // DTW timestamps are assigned. After committing tokens up to time=2.0,
        // next insert should skip tokens with start <= 2.0.
        let mut buf = HypothesisBuffer::new();

        // Round 1: tokens with DTW timestamps
        buf.insert(vec![
            tok_timed(1, "A", 0.0, 1.0),
            tok_timed(2, "B", 1.0, 2.0),
            tok_timed(3, "C", 2.0, 3.0),
        ]);
        buf.flush(); // buffer = [A, B, C], nothing committed

        // Round 2: same tokens → A,B,C committed, buffer empty
        buf.insert(vec![
            tok_timed(1, "A", 0.0, 1.0),
            tok_timed(2, "B", 1.0, 2.0),
            tok_timed(3, "C", 2.0, 3.0),
            tok_timed(4, "D", 3.0, 4.0),
        ]);
        let committed = buf.flush();
        assert_eq!(committed.len(), 3); // A, B, C
        assert_eq!(buf.last_committed_time, 3.0);

        // Round 3: decoder outputs full buffer again including already-committed A,B,C
        // Time filter should trim A (start=0.0), B (start=1.0), C (start=2.0)
        // because last_committed_time=3.0, and all have start <= 3.0
        buf.insert(vec![
            tok_timed(1, "A", 0.0, 1.0),
            tok_timed(2, "B", 1.0, 2.0),
            tok_timed(3, "C", 2.0, 3.0),
            tok_timed(4, "D", 3.0, 4.0),
            tok_timed(5, "E", 4.0, 5.0),
        ]);
        // After time-trim: only tokens with start > 3.0 remain → [E] (start=4.0)
        // After prefix strip: D is in committed_in_buffer (from round 2 buffer),
        // but D was tentative, not committed, so it should appear.
        // Verifying new is set correctly:
        let tentative = &buf.new;
        // Should NOT contain A (start=0.0 <= 3.0)
        assert!(
            !tentative.iter().any(|t| t.token_id == 1),
            "A (start=0.0) should be filtered by time: {:?}",
            tentative,
        );
    }

    #[test]
    fn test_time_filter_does_not_apply_without_timestamps() {
        // When tokens have no timestamps (start=0.0, end=0.0),
        // time-filter should not strip them
        let mut buf = HypothesisBuffer::new();
        buf.insert(vec![tok(1, "A"), tok(2, "B")]);
        buf.flush();
        buf.insert(vec![tok(1, "A"), tok(2, "B")]);
        let committed = buf.flush();
        assert_eq!(committed.len(), 2);
        // last_committed_time = 0.0 (because end=0.0)

        // New insert with no timestamps should work normally
        buf.insert(vec![tok(1, "A"), tok(2, "B"), tok(3, "C")]);
        let _tentative = buf.get_tentative();
        // After prefix strip: A,B removed (committed), C remains... but flush not called
        // new should be [C] (after strip_committed_prefix)
        assert_eq!(buf.new.len(), 1);
        assert_eq!(buf.new[0].token_id, 3);
    }

    #[test]
    fn test_time_filter_preserves_content_after_committed_time() {
        // Ensure that no content tokens after last_committed_time are dropped
        let mut buf = HypothesisBuffer::new();

        // Commit up to time 2.0
        buf.insert(vec![
            tok_timed(1, "A", 0.5, 1.0),
            tok_timed(2, "B", 1.0, 2.0),
        ]);
        buf.flush();
        buf.insert(vec![
            tok_timed(1, "A", 0.5, 1.0),
            tok_timed(2, "B", 1.0, 2.0),
        ]);
        buf.flush(); // A,B committed. last_committed_time=2.0

        // New tokens: full re-decode including committed prefix + new content
        buf.insert(vec![
            tok_timed(1, "A", 0.5, 1.0),
            tok_timed(2, "B", 1.0, 2.0),
            tok_timed(3, "C", 2.5, 3.0),
            tok_timed(4, "D", 3.0, 4.0),
            tok_timed(5, "E", 4.0, 5.0),
        ]);
        // After time-trim: A(0.5<=2.0), B(1.0<=2.0) removed → [C, D, E]
        // After prefix strip: committed=[A,B], but remaining starts with C → no strip
        // new = [C, D, E]
        assert_eq!(buf.new.len(), 3, "new should be [C, D, E]: {:?}", buf.new);
        assert_eq!(buf.new[0].token_id, 3);
        assert_eq!(buf.new[1].token_id, 4);
        assert_eq!(buf.new[2].token_id, 5);
    }

    #[test]
    fn test_time_trim_does_not_double_strip() {
        // Verify that time-trim and strip_committed_prefix are not both applied,
        // which would cause legitimate new tokens to be dropped.
        let mut buf = HypothesisBuffer::new();

        // Commit [A, B, C] with timestamps
        buf.insert(vec![
            tok_timed(1, "A", 0.0, 1.0),
            tok_timed(2, "B", 1.0, 2.0),
            tok_timed(3, "C", 2.0, 3.0),
        ]);
        buf.flush();
        buf.insert(vec![
            tok_timed(1, "A", 0.0, 1.0),
            tok_timed(2, "B", 1.0, 2.0),
            tok_timed(3, "C", 2.0, 3.0),
        ]);
        buf.flush(); // A, B, C committed, last_committed_time=3.0

        // Decoder re-produces full buffer with new tokens D, E, F appended.
        // D has token_id=4 which could be anchor-matched by strip_committed_prefix
        // if it were applied after time-trim.
        buf.insert(vec![
            tok_timed(1, "A", 0.0, 1.0),
            tok_timed(2, "B", 1.0, 2.0),
            tok_timed(3, "C", 2.0, 3.0),
            tok_timed(4, "D", 3.5, 4.0),
            tok_timed(5, "E", 4.0, 5.0),
            tok_timed(6, "F", 5.0, 6.0),
        ]);
        // time-trim: A(0.0), B(1.0), C(2.0) all have start <= 3.0 → trimmed
        // D(3.5) is the first with start > 3.0 → kept along with E, F
        // strip_committed_prefix must NOT run, so D is preserved
        assert_eq!(buf.new.len(), 3, "expected [D, E, F], got: {:?}", buf.new);
        assert_eq!(buf.new[0].token_id, 4);
        assert_eq!(buf.new[0].text, "D");
        assert_eq!(buf.new[1].token_id, 5);
        assert_eq!(buf.new[2].token_id, 6);
    }

    #[test]
    fn test_time_trim_boundary_preserves_contiguous_token() {
        // Python-compatible start-based time-trim with 0.1s margin.
        // Tokens with start > last_committed_time - 0.1 are preserved.
        let mut buf = HypothesisBuffer::new();

        // Commit A (end=3.0) → last_committed_time=3.0
        buf.insert(vec![tok_timed(1, "A", 0.0, 3.0)]);
        buf.flush();
        buf.insert(vec![tok_timed(1, "A", 0.0, 3.0)]);
        buf.flush();
        assert_eq!(buf.last_committed_time, 3.0);

        // Decoder re-produces A plus new B(start=3.0) and C(start=4.0).
        // start-based: A(start=0.0 <= 2.9) trimmed, B(start=3.0 > 2.9) kept, C kept.
        buf.insert(vec![
            tok_timed(1, "A", 0.0, 3.0),
            tok_timed(2, "B", 3.0, 4.0),
            tok_timed(3, "C", 4.0, 5.0),
        ]);
        assert_eq!(
            buf.new.len(),
            2,
            "B at boundary should be preserved: {:?}",
            buf.new
        );
        assert_eq!(buf.new[0].token_id, 2);
        assert_eq!(buf.new[0].text, "B");
        assert_eq!(buf.new[1].token_id, 3);
    }

    #[test]
    fn test_decoder_output_fluctuation_resilience() {
        // Simulates decoder output instability: same audio produces different tokens
        let mut buf = HypothesisBuffer::new();

        // Round 1: decoder outputs [A, B, C, D]
        buf.insert(vec![tok(1, "A"), tok(2, "B"), tok(3, "C"), tok(4, "D")]);
        buf.flush(); // buffer = [A, B, C, D]

        // Round 2: decoder outputs [A, B, X, Y] — C,D changed to X,Y
        buf.insert(vec![tok(1, "A"), tok(2, "B"), tok(10, "X"), tok(11, "Y")]);
        let committed = buf.flush();
        // A, B confirmed; buffer = [X, Y]
        assert_eq!(committed.len(), 2);

        // Round 3: decoder outputs [X, Y, Z]
        buf.insert(vec![tok(10, "X"), tok(11, "Y"), tok(12, "Z")]);
        let committed = buf.flush();
        // X, Y confirmed; buffer = [Z]
        assert_eq!(committed.len(), 2);

        assert_eq!(buf.get_committed().len(), 4); // A, B, X, Y
    }

    #[test]
    fn test_reset_with_time() {
        let mut buf = HypothesisBuffer::new();

        // Commit some tokens with timestamps
        buf.insert(vec![
            tok_timed(1, "A", 0.0, 1.0),
            tok_timed(2, "B", 1.0, 2.0),
        ]);
        buf.flush();
        buf.insert(vec![
            tok_timed(1, "A", 0.0, 1.0),
            tok_timed(2, "B", 1.0, 2.0),
        ]);
        buf.flush(); // A, B committed, last_committed_time=2.0

        // reset_with_time clears all state but sets last_committed_time
        buf.reset_with_time(5.0);
        assert!(buf.get_committed().is_empty());
        assert!(buf.get_tentative().is_empty());

        // Verify time-trim still works with the preserved offset
        buf.insert(vec![
            tok_timed(3, "C", 3.0, 4.0),
            tok_timed(4, "D", 5.0, 6.0),
            tok_timed(5, "E", 6.0, 7.0),
        ]);
        // C(end=4.0 <= 5.0) should be trimmed, D(end=6.0 > 5.0) and E kept
        assert_eq!(buf.new.len(), 2, "expected [D, E]: {:?}", buf.new);
        assert_eq!(buf.new[0].token_id, 4);
        assert_eq!(buf.new[1].token_id, 5);
    }

    #[test]
    fn test_ngram_safety_dedup_after_time_trim() {
        let mut buf = HypothesisBuffer::new();

        // Commit [A, B, C] with timestamps
        buf.insert(vec![
            tok_timed(1, "A", 0.0, 1.0),
            tok_timed(2, "B", 1.0, 2.0),
            tok_timed(3, "C", 2.0, 3.0),
        ]);
        buf.flush();
        buf.insert(vec![
            tok_timed(1, "A", 0.0, 1.0),
            tok_timed(2, "B", 1.0, 2.0),
            tok_timed(3, "C", 2.0, 3.0),
        ]);
        buf.flush(); // A, B, C committed, last_committed_time=3.0

        // Decoder re-produces with overlap: C appears again after start-based time-trim
        buf.insert(vec![
            tok_timed(1, "A", 0.0, 1.0), // trimmed (start=0.0 <= 2.9)
            tok_timed(2, "B", 1.0, 3.5), // trimmed (start=1.0 <= 2.9)
            tok_timed(3, "C", 3.5, 4.0), // kept (start=3.5 > 2.9) but overlaps committed
            tok_timed(4, "D", 4.0, 5.0), // new content
        ]);
        // After time-trim: [C, D]
        // After n-gram safety: committed ends [A,B,C], new starts [C,D]
        // i=1: committed[-1:]=[C] vs new[:1]=[C] → match! strip 1 (break)
        // Result: [D]
        assert_eq!(
            buf.new.len(),
            1,
            "expected [D] after n-gram dedup: {:?}",
            buf.new
        );
        assert_eq!(buf.new[0].token_id, 4);
        assert_eq!(buf.new[0].text, "D");
    }

    #[test]
    fn test_trim_committed_preserves_buffer() {
        let mut buf = HypothesisBuffer::new();

        // Set up: commit [A, B, C], then have [D, E] in buffer (tentative)
        buf.insert(vec![
            tok_timed(1, "A", 0.0, 1.0),
            tok_timed(2, "B", 1.0, 2.0),
            tok_timed(3, "C", 2.0, 3.0),
        ]);
        buf.flush();
        buf.insert(vec![
            tok_timed(1, "A", 0.0, 1.0),
            tok_timed(2, "B", 1.0, 2.0),
            tok_timed(3, "C", 2.0, 3.0),
            tok_timed(4, "D", 3.0, 4.0),
            tok_timed(5, "E", 4.0, 5.0),
        ]);
        let committed = buf.flush(); // A, B, C committed; buffer = [D, E]
        assert_eq!(committed.len(), 3);

        // trim_committed_before with min_keep=20: only 3 committed tokens,
        // so nothing is trimmed (below min_keep threshold)
        buf.trim_committed_before(2.5);
        assert_eq!(buf.get_committed().len(), 3);
        // buffer (tentative) should be untouched
        assert_eq!(buf.get_tentative().len(), 2);
        assert_eq!(buf.get_tentative()[0].text, "D");
        assert_eq!(buf.get_tentative()[1].text, "E");
    }

    #[test]
    fn test_flush_text_comparison() {
        // After audio trim the decoder may assign different token_ids to the
        // same text. flush() should match by text, not token_id.
        let mut buf = HypothesisBuffer::new();

        // Round 1: [A(id=1), B(id=2), C(id=3)] → buffer
        buf.insert(vec![tok(1, "A"), tok(2, "B"), tok(3, "C")]);
        buf.flush(); // buffer = [A, B, C]

        // Round 2: same text but different token_ids (post-trim re-encoding)
        buf.insert(vec![tok(101, "A"), tok(102, "B"), tok(103, "D")]);
        let committed = buf.flush();
        // A and B should match by text even though token_ids differ
        assert_eq!(
            committed.len(),
            2,
            "expected A,B committed: {:?}",
            committed
        );
        assert_eq!(committed[0].text, "A");
        assert_eq!(committed[1].text, "B");
        // buffer = [D]
        assert_eq!(buf.get_tentative().len(), 1);
        assert_eq!(buf.get_tentative()[0].text, "D");
    }

    #[test]
    fn test_ngram_dedup_text_comparison_after_trim() {
        // After audio trim, decoder re-produces same text with different token_ids.
        // n-gram dedup in insert() should catch this via text comparison.
        let mut buf = HypothesisBuffer::new();

        // Commit [A, B, C] with timestamps
        buf.insert(vec![
            tok_timed(1, "A", 0.0, 1.0),
            tok_timed(2, "B", 1.0, 2.0),
            tok_timed(3, "C", 2.0, 3.0),
        ]);
        buf.flush();
        buf.insert(vec![
            tok_timed(1, "A", 0.0, 1.0),
            tok_timed(2, "B", 1.0, 2.0),
            tok_timed(3, "C", 2.0, 3.0),
        ]);
        buf.flush(); // A, B, C committed, last_committed_time=3.0

        // Decoder re-produces B, C with DIFFERENT token_ids but same text
        buf.insert(vec![
            tok_timed(1, "A", 0.0, 1.0),   // trimmed (end <= 3.0)
            tok_timed(202, "B", 1.0, 3.5), // different id, same text
            tok_timed(303, "C", 3.5, 4.0), // different id, same text
            tok_timed(4, "D", 4.0, 5.0),   // new content
        ]);
        // After time-trim: [B(id=202), C(id=303), D(id=4)]
        // n-gram dedup compares TEXT: committed tail [B,C] == new head [B,C] → strip 2
        assert_eq!(
            buf.new.len(),
            1,
            "expected [D] after text-based n-gram dedup: {:?}",
            buf.new
        );
        assert_eq!(buf.new[0].text, "D");
    }

    #[test]
    fn test_trim_tentative_before() {
        let mut buf = HypothesisBuffer::new();

        // Set up: commit [A, B, C], then have [D, E] in buffer (tentative)
        buf.insert(vec![
            tok_timed(1, "A", 0.0, 1.0),
            tok_timed(2, "B", 1.0, 2.0),
            tok_timed(3, "C", 2.0, 3.0),
        ]);
        buf.flush();
        buf.insert(vec![
            tok_timed(1, "A", 0.0, 1.0),
            tok_timed(2, "B", 1.0, 2.0),
            tok_timed(3, "C", 2.0, 3.0),
            tok_timed(4, "D", 3.0, 4.0),
            tok_timed(5, "E", 4.0, 5.0),
        ]);
        let committed = buf.flush(); // A, B, C committed; buffer = [D, E]
        assert_eq!(committed.len(), 3);

        // Also put something in new
        buf.new = vec![tok_timed(6, "F", 2.5, 3.5), tok_timed(7, "G", 4.5, 5.5)];

        // trim_tentative_before(3.5): remove tokens with end <= 3.5
        buf.trim_tentative_before(3.5);

        // buffer: D(end=4.0 > 3.5) kept, E(end=5.0 > 3.5) kept
        assert_eq!(buf.get_tentative().len(), 2);
        assert_eq!(buf.get_tentative()[0].text, "D");

        // new: F(end=3.5, not > 3.5) removed, G(end=5.5 > 3.5) kept
        assert_eq!(buf.new.len(), 1);
        assert_eq!(buf.new[0].text, "G");

        // committed_in_buffer should be untouched
        assert_eq!(buf.get_committed().len(), 3);
    }

    // --- Confidence validation tests ---

    fn tok_conf(id: u32, text: &str, confidence: f32) -> StreamingToken {
        StreamingToken {
            token_id: id,
            text: text.to_string(),
            confidence,
            start: 0.0,
            end: 0.0,
        }
    }

    /// Helper: create a token with both confidence and timestamps.
    fn tok_conf_timed(
        id: u32,
        text: &str,
        confidence: f32,
        start: f64,
        end: f64,
    ) -> StreamingToken {
        StreamingToken {
            token_id: id,
            text: text.to_string(),
            confidence,
            start,
            end,
        }
    }

    #[test]
    fn test_flush_with_confidence_commits_high_confidence_after_lcp() {
        // Confidence commit activates only after LCP warm-up (committed_in_buffer non-empty).
        // Uses timed tokens so insert() takes the time-trim path (not strip_committed_prefix).
        let mut buf = HypothesisBuffer::new();

        // Warm-up: LCP-commit [A, B, C] across two rounds
        buf.insert(vec![
            tok_conf_timed(1, "A", 0.99, 0.0, 1.0),
            tok_conf_timed(2, "B", 0.99, 1.0, 2.0),
            tok_conf_timed(3, "C", 0.90, 2.0, 3.0),
        ]);
        buf.flush();
        buf.insert(vec![
            tok_conf_timed(1, "A", 0.99, 0.0, 1.0),
            tok_conf_timed(2, "B", 0.99, 1.0, 2.0),
            tok_conf_timed(3, "C", 0.90, 2.0, 3.0),
        ]);
        buf.flush(); // A, B, C committed via LCP; last_committed_time=3.0

        // Round 1: new tokens after committed time → set buffer = [D, E, F]
        buf.insert(vec![
            tok_conf_timed(4, "D", 0.99, 3.0, 4.0),
            tok_conf_timed(5, "E", 0.99, 4.0, 5.0),
            tok_conf_timed(6, "F", 0.90, 5.0, 6.0),
        ]);
        buf.flush_with_confidence(Some(0.95)); // D, E committed by confidence; buffer = [F]

        // Round 2: F matches, "!" has high confidence → commit despite no buffer match.
        buf.insert(vec![
            tok_conf_timed(6, "F", 0.99, 5.0, 6.0),
            tok_conf_timed(10, "!", 0.98, 6.0, 7.0),
            tok_conf_timed(7, "G", 0.80, 7.0, 8.0),
        ]);
        let committed = buf.flush_with_confidence(Some(0.95));
        assert_eq!(committed.len(), 2, "expected [F, !]: {:?}", committed);
        assert_eq!(committed[0].text, "F");
        assert_eq!(committed[1].text, "!");
        assert_eq!(buf.get_tentative().len(), 1);
        assert_eq!(buf.get_tentative()[0].text, "G");
    }

    #[test]
    fn test_flush_with_confidence_skips_low_confidence() {
        // After LCP, buffer holds the new's remainder (tentative).
        // Confidence check applies to that remainder — low confidence tokens stay tentative.
        let mut buf = HypothesisBuffer::new();

        buf.insert(vec![
            tok_conf(1, "A", 0.99),
            tok_conf(2, "B", 0.99),
            tok_conf(3, "C", 0.99),
        ]);
        buf.flush(); // buffer = [A, B, C]

        // Round 2: A, B match → committed. Remainder [D(low), E(high)] becomes buffer.
        buf.insert(vec![
            tok_conf(1, "A", 0.99),
            tok_conf(2, "B", 0.99),
            tok_conf(4, "D", 0.50), // low confidence
            tok_conf(5, "E", 0.99), // high confidence but after low
        ]);
        let committed = buf.flush_with_confidence(Some(0.95));
        // LCP: A, B committed. Buffer after swap = [D, E].
        // Confidence: D (conf=0.50 < 0.95) → stop. E not reached.
        assert_eq!(committed.len(), 2, "expected [A, B]: {:?}", committed);
        assert_eq!(committed[0].text, "A");
        assert_eq!(committed[1].text, "B");
        // Buffer still has [D, E]
        assert_eq!(buf.get_tentative().len(), 2);
        assert_eq!(buf.get_tentative()[0].text, "D");
        assert_eq!(buf.get_tentative()[1].text, "E");
    }

    #[test]
    fn test_flush_with_confidence_none_behaves_like_lcp() {
        // threshold=None should behave identically to flush()
        let mut buf = HypothesisBuffer::new();

        buf.insert(vec![tok_conf(1, "A", 0.99), tok_conf(2, "B", 0.99)]);
        buf.flush(); // buffer = [A, B]

        buf.insert(vec![tok_conf(1, "A", 0.99), tok_conf(3, "C", 0.99)]);
        let committed = buf.flush_with_confidence(None);
        // LCP: A matches → committed. B vs C → break.
        // No confidence check (None) → buffer = [C]
        assert_eq!(committed.len(), 1);
        assert_eq!(committed[0].text, "A");
        assert_eq!(buf.get_tentative().len(), 1);
        assert_eq!(buf.get_tentative()[0].text, "C");
    }

    #[test]
    fn test_flush_with_confidence_skips_during_warmup() {
        // Before any LCP commit (committed_in_buffer empty), confidence commit
        // is suppressed to prevent garbage fragments from decoder warm-up.
        let mut buf = HypothesisBuffer::new();

        // Round 1: set buffer
        buf.insert(vec![tok_conf(1, "A", 0.99), tok_conf(2, "B", 0.99)]);
        buf.flush_with_confidence(Some(0.95)); // buffer = [A, B], nothing committed

        // Round 2: A matches via LCP, but B vs C → mismatch.
        // Without warm-up guard, confidence would commit A,B,C all.
        // With guard: only LCP match (A) is committed.
        buf.insert(vec![
            tok_conf(1, "A", 0.99),
            tok_conf(2, "B", 0.99),
            tok_conf(3, "C", 0.99),
        ]);
        let committed = buf.flush_with_confidence(Some(0.95));
        // LCP: A matches → committed. B matches → committed. C has no buffer → break.
        assert_eq!(
            committed.len(),
            2,
            "expected [A, B] via LCP only: {:?}",
            committed
        );
        assert_eq!(committed[0].text, "A");
        assert_eq!(committed[1].text, "B");
        assert_eq!(buf.get_tentative().len(), 1);
        assert_eq!(buf.get_tentative()[0].text, "C");
    }

    #[test]
    fn test_flush_with_confidence_commits_mismatched_high_conf_token() {
        // After warm-up, high-confidence tokens commit even when buffer disagrees.
        let mut buf = HypothesisBuffer::new();

        // Warm-up: LCP-commit [A, B]
        buf.insert(vec![
            tok_conf_timed(1, "A", 0.99, 0.0, 1.0),
            tok_conf_timed(2, "B", 0.99, 1.0, 2.0),
        ]);
        buf.flush();
        buf.insert(vec![
            tok_conf_timed(1, "A", 0.99, 0.0, 1.0),
            tok_conf_timed(2, "B", 0.99, 1.0, 2.0),
        ]);
        buf.flush(); // A, B committed; last_committed_time=2.0

        // Round 1: set buffer = [C, D, E, F]
        buf.insert(vec![
            tok_conf_timed(3, "C", 0.99, 2.0, 3.0),
            tok_conf_timed(4, "D", 0.99, 3.0, 4.0),
            tok_conf_timed(5, "E", 0.90, 4.0, 5.0),
            tok_conf_timed(6, "F", 0.90, 5.0, 6.0),
        ]);
        buf.flush_with_confidence(Some(0.95)); // C,D committed by conf; buffer=[E,F]

        // Round 2: E matches via confidence. "!" mismatches F but high conf → commit.
        buf.insert(vec![
            tok_conf_timed(5, "E", 0.99, 4.0, 5.0),
            tok_conf_timed(10, "!", 0.98, 5.0, 6.0),
            tok_conf_timed(11, "G", 0.50, 6.0, 7.0),
        ]);
        let committed = buf.flush_with_confidence(Some(0.95));
        assert_eq!(committed.len(), 2, "expected [E, !]: {:?}", committed);
        assert_eq!(committed[0].text, "E");
        assert_eq!(committed[1].text, "!");
        assert_eq!(buf.get_tentative().len(), 1);
        assert_eq!(buf.get_tentative()[0].text, "G");
    }

    #[test]
    fn test_flush_with_confidence_consecutive_high_conf() {
        // After warm-up, consecutive high-confidence tokens all commit.
        let mut buf = HypothesisBuffer::new();

        // Warm-up: LCP-commit [A]
        buf.insert(vec![tok_conf_timed(1, "A", 0.99, 0.0, 1.0)]);
        buf.flush();
        buf.insert(vec![tok_conf_timed(1, "A", 0.99, 0.0, 1.0)]);
        buf.flush(); // A committed; last_committed_time=1.0

        // Set buffer = [B, C]
        buf.insert(vec![
            tok_conf_timed(2, "B", 0.99, 1.0, 2.0),
            tok_conf_timed(3, "C", 0.90, 2.0, 3.0),
        ]);
        buf.flush_with_confidence(Some(0.95)); // B committed by conf; buffer=[C]

        // C matches (conf+text). X mismatches but high conf → commit.
        // Y high conf, buffer empty → commit. Z low conf → stop.
        buf.insert(vec![
            tok_conf_timed(3, "C", 0.99, 2.0, 3.0),
            tok_conf_timed(10, "X", 0.97, 3.0, 4.0),
            tok_conf_timed(11, "Y", 0.96, 4.0, 5.0),
            tok_conf_timed(12, "Z", 0.50, 5.0, 6.0),
        ]);
        let committed = buf.flush_with_confidence(Some(0.95));
        assert_eq!(committed.len(), 3, "expected [C, X, Y]: {:?}", committed);
        assert_eq!(committed[0].text, "C");
        assert_eq!(committed[1].text, "X");
        assert_eq!(committed[2].text, "Y");
        assert_eq!(buf.get_tentative().len(), 1);
        assert_eq!(buf.get_tentative()[0].text, "Z");
    }

    #[test]
    fn test_flush_with_confidence_commits_when_buffer_empty() {
        // After warm-up, when buffer is exhausted, high-confidence tokens still commit.
        let mut buf = HypothesisBuffer::new();

        // Warm-up: LCP-commit [A]
        buf.insert(vec![tok_conf_timed(1, "A", 0.99, 0.0, 1.0)]);
        buf.flush();
        buf.insert(vec![tok_conf_timed(1, "A", 0.99, 0.0, 1.0)]);
        buf.flush(); // A committed; last_committed_time=1.0

        // Round 1: set buffer = [B]
        buf.insert(vec![tok_conf_timed(2, "B", 0.99, 1.0, 2.0)]);
        buf.flush_with_confidence(Some(0.95)); // B committed by conf; buffer=[]

        // Round 2: buffer empty. X, Y, Z all new.
        // X: conf 0.97, buffer empty → commit OK
        // Y: conf 0.96, buffer empty → commit OK
        // Z: conf 0.50 → fails confidence, buffer empty → break
        buf.insert(vec![
            tok_conf_timed(10, "X", 0.97, 2.0, 3.0),
            tok_conf_timed(11, "Y", 0.96, 3.0, 4.0),
            tok_conf_timed(12, "Z", 0.50, 4.0, 5.0),
        ]);
        let committed = buf.flush_with_confidence(Some(0.95));
        assert_eq!(committed.len(), 2, "expected [X, Y]: {:?}", committed);
        assert_eq!(committed[0].text, "X");
        assert_eq!(committed[1].text, "Y");
        assert_eq!(buf.get_tentative().len(), 1);
        assert_eq!(buf.get_tentative()[0].text, "Z");
    }

    #[test]
    fn test_discard_new_preserves_buffer_for_next_lcp() {
        // discard_new() should clear new without affecting buffer,
        // so the next round's LCP matching still works correctly.
        let mut buf = HypothesisBuffer::new();

        // Round 1: set buffer = [A, B, C]
        buf.insert(vec![tok(1, "A"), tok(2, "B"), tok(3, "C")]);
        buf.flush(); // buffer = [A, B, C]

        // Round 2: insert new tokens then discard (simulates rewind)
        buf.insert(vec![tok(1, "A"), tok(10, "X")]);
        buf.discard_new();
        // buffer should still be [A, B, C] from round 1
        assert_eq!(buf.get_tentative().len(), 3);
        assert_eq!(buf.get_tentative()[0].text, "A");
        assert_eq!(buf.get_tentative()[2].text, "C");

        // Round 3: normal insert — LCP should match against preserved buffer
        buf.insert(vec![tok(1, "A"), tok(2, "B"), tok(3, "C"), tok(4, "D")]);
        let committed = buf.flush();
        // A, B, C match buffer → committed
        assert_eq!(committed.len(), 3, "expected [A, B, C]: {:?}", committed);
        assert_eq!(committed[0].text, "A");
        assert_eq!(committed[2].text, "C");
        // buffer = [D]
        assert_eq!(buf.get_tentative().len(), 1);
        assert_eq!(buf.get_tentative()[0].text, "D");
    }

    #[test]
    fn test_trim_tentative_preserves_zero_timestamps() {
        let mut buf = HypothesisBuffer::new();

        // Tokens with end=0.0 should always be preserved
        buf.buffer = vec![
            tok_timed(1, "A", 0.0, 0.0),
            tok_timed(2, "B", 1.0, 2.0),
            tok_timed(3, "C", 3.0, 4.0),
        ];

        buf.trim_tentative_before(3.0);
        // A(end=0.0) preserved, B(end=2.0 <= 3.0) removed, C(end=4.0 > 3.0) preserved
        assert_eq!(buf.get_tentative().len(), 2);
        assert_eq!(buf.get_tentative()[0].text, "A");
        assert_eq!(buf.get_tentative()[1].text, "C");
    }

    #[test]
    fn test_trim_committed_before_preserves_min_keep_tokens() {
        let mut buf = HypothesisBuffer::new();
        // 30 tokens, trim at time that would remove 15, but only 10 are trimmable
        let tokens: Vec<StreamingToken> = (0..30)
            .map(|i| tok_timed(i as u32, &format!("W{}", i), i as f64, (i + 1) as f64))
            .collect();
        buf.insert(tokens.clone());
        buf.flush();
        buf.insert(tokens);
        buf.flush();

        // All 30 committed. Trim before 15.5 → tokens W0..W14 (end 1..15) eligible
        // trimmable = 30 - 20 = 10, so only W0..W9 removed
        buf.trim_committed_before(15.5);
        assert_eq!(buf.committed_in_buffer.len(), 20);
        assert_eq!(buf.committed_in_buffer[0].text, "W10");
        assert_eq!(buf.committed_in_buffer[19].text, "W29");
    }
}
