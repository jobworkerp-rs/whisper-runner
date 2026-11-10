use anyhow::Result;
use whisper_lib::whisper::segment::Segment;
use whisper_protobuf::protobuf::whisper::whisper_result::WhisperSegment;

/// Converts decoded segments to the result proto, refusing to emit times that
/// consumers cannot place on a timeline (non-finite or negative).
pub fn segments_to_proto(segs: Vec<Segment>) -> Result<Vec<WhisperSegment>> {
    segs.into_iter()
        .enumerate()
        .map(|(i, s)| {
            if !(s.start >= 0.0 && s.duration >= 0.0 && s.end().is_finite()) {
                anyhow::bail!(
                    "invalid segment time: segments[{i}] start={} duration={}",
                    s.start,
                    s.duration
                );
            }
            Ok(WhisperSegment {
                start: s.start,
                duration: s.duration,
                text: s.dr.text,
                avg_logprob: s.dr.avg_logprob,
                no_speech_prob: s.dr.no_speech_prob,
                timestamp_adjusted: s.timestamp_adjusted,
            })
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use whisper_lib::whisper::segment::DecodingResult;

    fn decoded_segment(start: f64, duration: f64) -> Segment {
        Segment {
            start,
            duration,
            dr: DecodingResult {
                tokens: vec![1, 2],
                text: " hello".to_string(),
                avg_logprob: -0.7,
                no_speech_prob: 0.2,
                compression_ratio: f64::NAN,
                ..Default::default()
            },
            timestamp_adjusted: true,
        }
    }

    #[test]
    fn segments_to_proto_carries_times_text_and_quality() {
        let segs = segments_to_proto(vec![decoded_segment(1.5, 0.0)]).unwrap();
        assert_eq!(
            segs,
            vec![WhisperSegment {
                start: 1.5,
                duration: 0.0,
                text: " hello".to_string(),
                avg_logprob: -0.7,
                no_speech_prob: 0.2,
                timestamp_adjusted: true,
            }]
        );
    }

    #[test]
    fn segments_to_proto_rejects_invalid_times() {
        for (start, duration) in [
            (0.34, -0.12),
            (-0.01, 1.0),
            (f64::NAN, 1.0),
            (0.0, f64::INFINITY),
            (f64::MAX, f64::MAX),
        ] {
            let err = segments_to_proto(vec![
                decoded_segment(0.0, 1.0),
                decoded_segment(start, duration),
            ])
            .expect_err("invalid time must be rejected");
            assert!(err.to_string().contains("segments[1]"), "{err}");
        }
    }
}
