use once_cell::sync::Lazy;
use regex::Regex;
use serde::{Deserialize, Serialize};

#[allow(dead_code)]
#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq)]
pub struct DecodingResult {
    pub tokens: Vec<u32>,
    pub text: String,
    pub avg_logprob: f64,
    pub no_speech_prob: f64,
    pub temperature: f64,
    pub compression_ratio: f64,
}

#[allow(dead_code)]
#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq)]
pub struct Segment {
    pub start: f64,
    pub duration: f64,
    pub dr: DecodingResult,
    /// True when start/duration were inferred or clamped because the decoded
    /// timestamp tags were missing or non-monotonic.
    #[serde(default)]
    pub timestamp_adjusted: bool,
}

/// whisper v3 timestamp tag inserted into text
static SEG_REGEX: Lazy<Regex> = Lazy::new(|| Regex::new(r"<\|([\d\.]+)\|>").unwrap());

// XXX vtt formating logic
impl Segment {
    fn vtt_header() -> String {
        "WEBVTT\n\n".to_owned()
    }
    pub fn build_vtt(segs: &Vec<Segment>) -> String {
        let mut vtt = Self::vtt_header();
        for seg in segs {
            vtt.push_str(&seg.vtt_cue());
        }
        vtt
    }
    /// Splits a decoded window into segments using its timestamp tags.
    ///
    /// Tags are relative to the window start. Decoded tags are not guaranteed to
    /// be well-formed, so times are clamped to stay monotonic (a segment never
    /// starts before the previous one ends, and never ends before it starts),
    /// and missing begin/end tags fall back to the previous end / window end.
    /// Any such correction marks the segment `timestamp_adjusted` instead of
    /// dropping its text.
    pub fn divide_by_ts_str(self) -> Vec<Segment> {
        let divided =
            command_utils::text::SentenceSplitter::split_with_div_regex(&SEG_REGEX, self.text());
        if divided.len() == 1 {
            return vec![self];
        }
        let mut segments: Vec<Segment> = vec![];
        let mut begin: Option<f64> = None;
        let mut text: Option<String> = None;
        for piece in divided {
            match SEG_REGEX.captures(piece).map(|c| c[1].parse::<f64>()) {
                Some(Ok(ts)) => {
                    let ts = self.start + ts;
                    match text.take() {
                        Some(t) => segments.push(self.sub_segment(
                            segments.last(),
                            begin.take(),
                            Some(ts),
                            t,
                        )),
                        None => begin = Some(ts),
                    }
                }
                Some(Err(_)) => tracing::warn!("invalid ts string: {}", piece),
                None => text.get_or_insert_with(String::new).push_str(piece),
            }
        }
        if let Some(t) = text {
            segments.push(self.sub_segment(segments.last(), begin, None, t));
        }
        segments
    }

    /// Builds a segment of this window, clamping `begin`/`end` (absolute seconds)
    /// so that it starts no earlier than `prev` ends and has non-negative duration.
    fn sub_segment(
        &self,
        prev: Option<&Segment>,
        begin: Option<f64>,
        end: Option<f64>,
        text: String,
    ) -> Segment {
        const LOG_TEXT_CHARS: usize = 100;
        let floor = prev.map_or(self.start, Segment::end);
        let start = begin.unwrap_or(floor).max(floor);
        let raw_end = end.unwrap_or_else(|| self.end());
        let end_time = raw_end.max(start);
        let clamped = begin.is_some_and(|b| b != start) || raw_end != end_time;
        if clamped {
            tracing::warn!(
                "non-monotonic timestamp tags clamped: begin={:?} end={:?} -> start={} end={}, text={:?}",
                begin,
                end,
                start,
                end_time,
                text.chars().take(LOG_TEXT_CHARS).collect::<String>()
            );
        }
        Segment {
            start,
            duration: end_time - start,
            dr: DecodingResult {
                tokens: vec![], // omit
                text,
                ..self.dr.clone()
            },
            timestamp_adjusted: clamped || begin.is_none() || end.is_none(),
        }
    }

    //extract floating number 3 chars as string from f64
    fn floating_num_str(num: f64) -> String {
        let mut num_str = format!("{:.03}", num);
        // trim before floating point
        num_str = num_str
            .trim_start_matches(['-', '0', '1', '2', '3', '4', '5', '6', '7', '8', '9'])
            .to_string();
        num_str
    }
    pub fn text(&self) -> &str {
        &self.dr.text
    }
    pub fn start(&self) -> f64 {
        self.start
    }
    pub fn start_hms(&self) -> String {
        let secs = self.start as u32;
        let mins = secs / 60;
        let secs = secs % 60;
        let hours = mins / 60;
        let mins = mins % 60;
        format!(
            "{:02}:{:02}:{:02}{}",
            hours,
            mins,
            secs,
            Self::floating_num_str(self.start)
        )
    }
    pub fn end_hms(&self) -> String {
        let end = self.start + self.duration;
        let secs = (end) as u32;
        let mins = secs / 60;
        let secs = secs % 60;
        let hours = mins / 60;
        let mins = mins % 60;
        format!(
            "{:02}:{:02}:{:02}{}",
            hours,
            mins,
            secs,
            Self::floating_num_str(end)
        )
    }
    pub fn end(&self) -> f64 {
        self.start + self.duration
    }
    // https://www.w3.org/TR/webvtt1/
    pub fn vtt_cue(&self) -> String {
        let start = self.start_hms();
        let end = self.end_hms();
        let text = self.text();
        format!("{} --> {}\n{}\n\n", start, end, text)
    }
}

#[cfg(test)]
mod test {
    use super::{DecodingResult, Segment};

    // test for Segment::floating_num
    #[test]
    fn test_segment_floating_num() {
        assert_eq!(Segment::floating_num_str(0.0001), ".000");
        assert_eq!(Segment::floating_num_str(1.0001), ".000");
        assert_eq!(Segment::floating_num_str(1f64), ".000");
        assert_eq!(Segment::floating_num_str(-1f64), ".000");
        assert_eq!(Segment::floating_num_str(0.0), ".000");
        assert_eq!(Segment::floating_num_str(20.10), ".100");
        assert_eq!(Segment::floating_num_str(-0.010), ".010");
        assert_eq!(Segment::floating_num_str(0.001), ".001");
        assert_eq!(Segment::floating_num_str(0.00001), ".000");
    }
    #[test]
    fn test_segment_divide_consecutive_windows() {
        let first = window(
            120.0,
            30.0,
            "<|7.54|> All the time.<|12.34|><|12.98|> Interviews.<|15.50|><|16.04|> I'm your host.<|17.74|><|19.46|> The idea<|24.38|><|24.38|>",
        );
        let next = window(150.0, 30.0, "<|0.00|> Next time.<|12.34|><|28.34|>");
        let segs = [first.divide_by_ts_str(), next.divide_by_ts_str()].concat();
        let expected = [
            (127.54, 4.80, " All the time."),
            (132.98, 2.52, " Interviews."),
            (136.04, 1.70, " I'm your host."),
            (139.46, 4.92, " The idea"),
            (150.0, 12.34, " Next time."),
        ];
        assert_eq!(segs.len(), expected.len(), "{segs:?}");
        for (seg, (start, duration, text)) in segs.iter().zip(expected) {
            assert_seg(seg, start, duration, text, false);
        }
    }

    fn window(start: f64, duration: f64, text: &str) -> Segment {
        Segment {
            start,
            duration,
            dr: DecodingResult {
                text: text.to_string(),
                avg_logprob: -0.5,
                no_speech_prob: 0.1,
                ..Default::default()
            },
            timestamp_adjusted: false,
        }
    }

    fn assert_seg(seg: &Segment, start: f64, duration: f64, text: &str, adjusted: bool) {
        assert!(
            (seg.start - start).abs() < 1e-9
                && (seg.duration - duration).abs() < 1e-9
                && seg.text() == text
                && seg.timestamp_adjusted == adjusted,
            "segment: {seg:?}, expected: start={start} duration={duration} text={text:?} adjusted={adjusted}"
        );
    }

    #[test]
    fn test_divide_well_formed_tags_not_adjusted() {
        let segs = window(120.0, 30.0, "<|0.00|> a<|1.50|><|2.00|> b<|3.00|>").divide_by_ts_str();
        assert_eq!(segs.len(), 2);
        assert_seg(&segs[0], 120.0, 1.5, " a", false);
        assert_seg(&segs[1], 122.0, 1.0, " b", false);
        assert_eq!(segs[0].dr.avg_logprob, -0.5);
        assert_eq!(segs[0].dr.no_speech_prob, 0.1);
    }

    #[test]
    fn test_divide_reversed_tags_clamped_monotonic_and_text_kept() {
        // Tag sequence observed in production: end tag before its begin tag,
        // then a begin tag before the previous segment's start.
        let segs = window(0.0, 20.0, "<|0.34|>A<|0.22|><|0.30|>B<|1.00|>").divide_by_ts_str();
        assert_eq!(segs.len(), 2);
        assert_seg(&segs[0], 0.34, 0.0, "A", true);
        assert_seg(&segs[1], 0.34, 0.66, "B", true);
    }

    #[test]
    fn test_divide_trailing_text_without_end_tag_kept_until_window_end() {
        let segs = window(120.0, 30.0, "<|0.00|> foo<|5.00|><|5.00|> bar").divide_by_ts_str();
        assert_eq!(segs.len(), 2);
        assert_seg(&segs[0], 120.0, 5.0, " foo", false);
        assert_seg(&segs[1], 125.0, 25.0, " bar", true);
    }

    #[test]
    fn test_divide_leading_text_without_begin_tag_starts_at_window_start() {
        let segs = window(120.0, 30.0, " foo<|2.00|>").divide_by_ts_str();
        assert_eq!(segs.len(), 1);
        assert_seg(&segs[0], 120.0, 2.0, " foo", true);
    }

    #[test]
    fn test_divide_without_tags_returns_window_as_is() {
        let segs = window(30.0, 30.0, " plain text").divide_by_ts_str();
        assert_eq!(segs.len(), 1);
        assert_seg(&segs[0], 30.0, 30.0, " plain text", false);
    }

    #[test]
    fn test_divide_never_yields_negative_or_backward_times() {
        use rand::{Rng, SeedableRng};
        let mut rng = rand::rngs::StdRng::seed_from_u64(7);
        for _ in 0..1000 {
            let mut text = String::new();
            for i in 0..rng.random_range(1..12) {
                if rng.random_bool(0.6) {
                    text.push_str(&format!(
                        "<|{:.2}|>",
                        rng.random_range(0..1500) as f64 * 0.02
                    ));
                } else {
                    text.push_str(&format!(" t{i}"));
                }
            }
            let segs = window(60.0, 30.0, &text).divide_by_ts_str();
            let mut cursor = 60.0;
            for seg in &segs {
                assert!(
                    seg.start.is_finite() && seg.duration.is_finite(),
                    "{text}: {seg:?}"
                );
                assert!(seg.duration >= 0.0, "{text}: {seg:?}");
                assert!(seg.start >= cursor, "{text}: {seg:?}");
                cursor = seg.end();
            }
        }
    }
}
