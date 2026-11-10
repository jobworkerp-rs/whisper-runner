// Turns committed tokens into text segments without emitting U+FFFD.
//
// Whisper uses byte-level BPE, so one multi-byte UTF-8 character can be split
// across tokens. When a segment boundary falls inside such a character,
// decoding each side separately yields U+FFFD. Trailing incomplete tokens are
// therefore held back and prepended to the next commit.

use super::StreamingSegment;
use super::hypothesis_buffer::StreamingToken;

const REPLACEMENT: char = '\u{FFFD}';
/// A UTF-8 character is at most 4 bytes, so at most 3 trailing tokens can
/// belong to a still-incomplete character.
const MAX_PENDING_TOKENS: usize = 3;

#[derive(Debug, Default)]
pub struct SegmentDecoder {
    pending: Vec<StreamingToken>,
}

impl SegmentDecoder {
    /// Decode `tokens` (preceded by any held-back tokens) into a segment.
    /// Trailing tokens that end inside a multi-byte character are held back
    /// until the next call.
    pub fn commit(
        &mut self,
        tokens: Vec<StreamingToken>,
        decode: impl Fn(&[u32]) -> String,
    ) -> Option<StreamingSegment> {
        let mut all = self.take_pending_with(tokens);
        let ids: Vec<u32> = all.iter().map(|t| t.token_id).collect();
        let (hold, text) = split_incomplete_tail(&ids, &decode);
        self.pending = all.split_off(all.len() - hold);
        build_segment(&all, text)
    }

    /// Decode `tokens` (preceded by any held-back tokens) without holding
    /// anything back. Use when no continuation can follow (stream end, reset).
    pub fn commit_final(
        &mut self,
        tokens: Vec<StreamingToken>,
        decode: impl Fn(&[u32]) -> String,
    ) -> Option<StreamingSegment> {
        let all = self.take_pending_with(tokens);
        let ids: Vec<u32> = all.iter().map(|t| t.token_id).collect();
        build_segment(&all, decode(&ids))
    }

    pub fn clear(&mut self) {
        self.pending.clear();
    }

    fn take_pending_with(&mut self, tokens: Vec<StreamingToken>) -> Vec<StreamingToken> {
        let mut all = std::mem::take(&mut self.pending);
        all.extend(tokens);
        all
    }

    #[cfg(test)]
    fn pending_len(&self) -> usize {
        self.pending.len()
    }
}

/// Returns how many trailing tokens to hold back together with the decoded
/// text of the remaining ones. The hold count is the smallest one whose
/// removal makes the text stop ending in U+FFFD; it is 0 when the text is
/// already complete or no removal within `MAX_PENDING_TOKENS` helps (the
/// trailing bytes are garbage, not a split character).
fn split_incomplete_tail(ids: &[u32], decode: &dyn Fn(&[u32]) -> String) -> (usize, String) {
    let full = decode(ids);
    if !full.ends_with(REPLACEMENT) {
        return (0, full);
    }
    (1..=MAX_PENDING_TOKENS.min(ids.len()))
        .map(|k| (k, decode(&ids[..ids.len() - k])))
        .find(|(_, text)| !text.ends_with(REPLACEMENT))
        .unwrap_or((0, full))
}

fn build_segment(tokens: &[StreamingToken], text: String) -> Option<StreamingSegment> {
    let (first, last) = (tokens.first()?, tokens.last()?);
    // Remaining U+FFFD are orphan bytes whose counterpart was never seen
    // (e.g. dropped by overlap stripping or a reset); they carry no text.
    let text = text.replace(REPLACEMENT, "");
    if text.is_empty() {
        return None;
    }
    Some(StreamingSegment {
        start: first.start,
        duration: last.end - first.start,
        text,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashMap;

    /// Byte-level vocabulary mimicking Whisper's ByteLevel decoder,
    /// which joins token bytes and decodes them with `from_utf8_lossy`.
    struct Vocab(HashMap<u32, Vec<u8>>);

    impl Vocab {
        fn new(entries: &[(u32, &[u8])]) -> Self {
            Self(entries.iter().map(|(id, b)| (*id, b.to_vec())).collect())
        }

        fn decode(&self, ids: &[u32]) -> String {
            let bytes: Vec<u8> = ids.iter().flat_map(|id| self.0[id].clone()).collect();
            String::from_utf8_lossy(&bytes).into_owned()
        }

        fn tok(&self, id: u32, start: f64, end: f64) -> StreamingToken {
            StreamingToken {
                token_id: id,
                text: self.decode(&[id]),
                confidence: 0.9,
                start,
                end,
            }
        }
    }

    // "途" = E9 80 94, "中" = E4 B8 AD, "😀" = F0 9F 98 80
    fn vocab() -> Vocab {
        Vocab::new(&[
            (1, b"hello"),
            (2, " world".as_bytes()),
            (3, "経過".as_bytes()),
            (10, &[0xE9, 0x80]),
            (11, &[0x94]),
            (12, "中".as_bytes()),
            (20, &[0xE9]),
            (21, &[0x80]),
            (30, &[0xF0]),
            (31, &[0x9F]),
            (32, &[0x98]),
            (33, &[0x80]),
            (40, &[0xAD]),
        ])
    }

    fn commit_seg(
        d: &mut SegmentDecoder,
        v: &Vocab,
        toks: Vec<StreamingToken>,
    ) -> Option<StreamingSegment> {
        d.commit(toks, |ids| v.decode(ids))
    }

    fn commit(d: &mut SegmentDecoder, v: &Vocab, toks: Vec<StreamingToken>) -> Option<String> {
        commit_seg(d, v, toks).map(|s| s.text)
    }

    fn commit_final(
        d: &mut SegmentDecoder,
        v: &Vocab,
        toks: Vec<StreamingToken>,
    ) -> Option<String> {
        d.commit_final(toks, |ids| v.decode(ids)).map(|s| s.text)
    }

    #[test]
    fn complete_text_passes_through() {
        let v = vocab();
        let mut d = SegmentDecoder::default();
        let seg = commit_seg(&mut d, &v, vec![v.tok(1, 0.0, 0.5), v.tok(2, 0.5, 1.0)]).unwrap();
        assert_eq!(seg.text, "hello world");
        assert_eq!(seg.start, 0.0);
        assert!((seg.duration - 1.0).abs() < 1e-9);
        assert_eq!(d.pending_len(), 0);
    }

    #[test]
    fn complete_japanese_passes_through() {
        let v = vocab();
        let mut d = SegmentDecoder::default();
        let text = commit(&mut d, &v, vec![v.tok(12, 0.0, 0.2), v.tok(3, 0.2, 0.5)]);
        assert_eq!(text.as_deref(), Some("中経過"));
        assert_eq!(d.pending_len(), 0);
    }

    #[test]
    fn char_split_into_two_tokens_is_carried_over() {
        let v = vocab();
        let mut d = SegmentDecoder::default();
        let first = commit(&mut d, &v, vec![v.tok(1, 0.0, 0.5), v.tok(10, 0.5, 0.6)]);
        assert_eq!(first.as_deref(), Some("hello"));
        assert_eq!(d.pending_len(), 1);

        let second = commit(&mut d, &v, vec![v.tok(11, 0.6, 0.7), v.tok(12, 0.7, 0.9)]);
        assert_eq!(second.as_deref(), Some("途中"));
        assert_eq!(d.pending_len(), 0);
    }

    #[test]
    fn char_split_into_three_tokens_is_carried_over() {
        let v = vocab();
        let mut d = SegmentDecoder::default();
        let first = commit(
            &mut d,
            &v,
            vec![v.tok(1, 0.0, 0.5), v.tok(20, 0.5, 0.6), v.tok(21, 0.6, 0.7)],
        );
        assert_eq!(first.as_deref(), Some("hello"));
        assert_eq!(d.pending_len(), 2);

        let second = commit(&mut d, &v, vec![v.tok(11, 0.7, 0.8)]);
        assert_eq!(second.as_deref(), Some("途"));
    }

    #[test]
    fn four_byte_char_split_into_four_tokens_is_carried_over() {
        let v = vocab();
        let mut d = SegmentDecoder::default();
        let first = commit(
            &mut d,
            &v,
            vec![
                v.tok(1, 0.0, 0.5),
                v.tok(30, 0.5, 0.6),
                v.tok(31, 0.6, 0.7),
                v.tok(32, 0.7, 0.8),
            ],
        );
        assert_eq!(first.as_deref(), Some("hello"));
        assert_eq!(d.pending_len(), 3);

        let second = commit(&mut d, &v, vec![v.tok(33, 0.8, 0.9)]);
        assert_eq!(second.as_deref(), Some("😀"));
    }

    #[test]
    fn consecutive_incomplete_commits_keep_holding() {
        let v = vocab();
        let mut d = SegmentDecoder::default();
        assert_eq!(commit(&mut d, &v, vec![v.tok(20, 0.0, 0.1)]), None);
        assert_eq!(d.pending_len(), 1);
        assert_eq!(commit(&mut d, &v, vec![v.tok(21, 0.1, 0.2)]), None);
        assert_eq!(d.pending_len(), 2);
        let text = commit(&mut d, &v, vec![v.tok(11, 0.2, 0.3), v.tok(12, 0.3, 0.4)]);
        assert_eq!(text.as_deref(), Some("途中"));
        assert_eq!(d.pending_len(), 0);
    }

    #[test]
    fn carried_token_start_becomes_next_segment_start() {
        let v = vocab();
        let mut d = SegmentDecoder::default();
        commit(&mut d, &v, vec![v.tok(1, 0.0, 0.5), v.tok(10, 0.5, 0.6)]);
        let seg = commit_seg(&mut d, &v, vec![v.tok(11, 0.6, 0.7), v.tok(12, 0.7, 0.9)]).unwrap();
        assert_eq!(seg.start, 0.5);
        assert!((seg.duration - 0.4).abs() < 1e-9);
    }

    #[test]
    fn orphan_leading_continuation_byte_is_dropped() {
        let v = vocab();
        let mut d = SegmentDecoder::default();
        let text = commit(&mut d, &v, vec![v.tok(11, 0.0, 0.1), v.tok(12, 0.1, 0.2)]);
        assert_eq!(text.as_deref(), Some("中"));
        assert_eq!(d.pending_len(), 0);
    }

    #[test]
    fn segment_of_only_orphan_bytes_never_leaks_fffd() {
        // A lone continuation byte is indistinguishable from an unfinished
        // character at the text level, so it may be held; it must still be
        // dropped once real text follows.
        let v = vocab();
        let mut d = SegmentDecoder::default();
        assert_eq!(commit(&mut d, &v, vec![v.tok(40, 0.0, 0.1)]), None);
        let text = commit(&mut d, &v, vec![v.tok(12, 0.1, 0.2)]);
        assert_eq!(text.as_deref(), Some("中"));
        assert_eq!(d.pending_len(), 0);
    }

    #[test]
    fn commit_final_completes_pending_with_continuation() {
        let v = vocab();
        let mut d = SegmentDecoder::default();
        commit(&mut d, &v, vec![v.tok(1, 0.0, 0.5), v.tok(10, 0.5, 0.6)]);
        let text = commit_final(&mut d, &v, vec![v.tok(11, 0.6, 0.7)]);
        assert_eq!(text.as_deref(), Some("途"));
        assert_eq!(d.pending_len(), 0);
    }

    #[test]
    fn commit_final_drops_unfinished_pending_without_fffd() {
        let v = vocab();
        let mut d = SegmentDecoder::default();
        commit(&mut d, &v, vec![v.tok(1, 0.0, 0.5), v.tok(10, 0.5, 0.6)]);
        assert_eq!(commit_final(&mut d, &v, vec![]), None);
        assert_eq!(d.pending_len(), 0);
    }

    #[test]
    fn commit_final_never_holds_back() {
        let v = vocab();
        let mut d = SegmentDecoder::default();
        let text = commit_final(&mut d, &v, vec![v.tok(1, 0.0, 0.5), v.tok(10, 0.5, 0.6)]);
        assert_eq!(text.as_deref(), Some("hello"));
        assert_eq!(d.pending_len(), 0);
    }

    #[test]
    fn commit_final_with_nothing_yields_none() {
        let v = vocab();
        let mut d = SegmentDecoder::default();
        assert_eq!(commit_final(&mut d, &v, vec![]), None);
    }

    #[test]
    fn clear_discards_pending() {
        let v = vocab();
        let mut d = SegmentDecoder::default();
        commit(&mut d, &v, vec![v.tok(1, 0.0, 0.5), v.tok(10, 0.5, 0.6)]);
        d.clear();
        assert_eq!(d.pending_len(), 0);
        let text = commit(&mut d, &v, vec![v.tok(12, 0.0, 0.1)]);
        assert_eq!(text.as_deref(), Some("中"));
    }

    #[test]
    fn hold_back_is_capped_at_max_pending_tokens() {
        // Five lead bytes in a row can never complete; only the last
        // MAX_PENDING_TOKENS may be held, and garbage must not leak as U+FFFD.
        let v = vocab();
        let mut d = SegmentDecoder::default();
        let toks = (0..5)
            .map(|i| v.tok(30, i as f64, i as f64 + 1.0))
            .collect();
        assert_eq!(commit(&mut d, &v, toks), None);
        assert!(d.pending_len() <= MAX_PENDING_TOKENS);
    }
}
