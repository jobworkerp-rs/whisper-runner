use crate::audio::SAMPLE_RATE;
use crate::audio::input::AudioNormalizedDecoder;
use crate::audio::resample::MyResampler;
use anyhow::Result;
use symphonia::core::io::MediaSource;

/// Source of 16kHz mono PCM delivered as consecutive, non-overlapping chunks.
pub trait PcmChunkProvider {
    /// Returns the next chunk, or `None` when all audio has been delivered.
    fn next_chunk(&mut self) -> Result<Option<Vec<f32>>>;
}

/// Streams PCM from an encoded audio file/stream, resampled to 16kHz.
pub struct DecodedAudioSource {
    audio_normalized_decoder: AudioNormalizedDecoder,
    resampler: Option<MyResampler>,
    chunk_length: usize,
    started: bool,
}

impl DecodedAudioSource {
    pub fn new_by_data(
        data: Box<dyn MediaSource>,
        ext: Option<&String>,
        buf_sec: f64,
        n_tracks: usize,
    ) -> Result<Self> {
        let audio = AudioNormalizedDecoder::new_by_data(data, ext, buf_sec, n_tracks)?;
        Ok(Self::new(audio, buf_sec as usize))
    }

    pub fn new_by_input(input: String, buf_sec: f64, n_tracks: usize) -> Result<Self> {
        let audio = AudioNormalizedDecoder::new(input, buf_sec, n_tracks)?;
        Ok(Self::new(audio, buf_sec as usize))
    }

    /// `chunk_length` must not exceed the decoder buffer duration, since the
    /// decoder buffer is shifted by exactly this length between chunks.
    pub fn new(audio: AudioNormalizedDecoder, chunk_length: usize) -> Self {
        Self {
            audio_normalized_decoder: audio,
            resampler: None,
            chunk_length,
            started: false,
        }
    }
}

impl PcmChunkProvider for DecodedAudioSource {
    fn next_chunk(&mut self) -> Result<Option<Vec<f32>>> {
        let sbuf = if self.started {
            self.audio_normalized_decoder
                .decode_buffered_fill_next(Some(self.chunk_length))?
        } else {
            self.started = true;
            Some(self.audio_normalized_decoder.get_buffer()?)
        };
        let Some(sbuf) = sbuf else {
            return Ok(None);
        };
        let rate = sbuf.spec().rate as usize;
        let samples = sbuf.planes().planes()[0];
        // The decoder buffer holds slightly more than one chunk (rounded up to
        // codec packets); only the part that the next shift discards is
        // returned so that chunks neither overlap nor leave gaps.
        let take = samples.len().min(self.chunk_length * rate);
        if take == 0 {
            return Ok(None);
        }
        let resampler = self
            .resampler
            .get_or_insert_with(|| MyResampler::new(rate, SAMPLE_RATE));
        Ok(Some(resampler.resample(&samples[..take])?))
    }
}

/// Chunked access to in-memory PCM, resampled to 16kHz up front.
pub struct InMemoryPcmSource {
    pcm_data: Vec<f32>,
    chunk_samples: usize,
    position: usize,
}

impl InMemoryPcmSource {
    /// * `pcm_data` - Mono f32 samples (resampled to 16kHz if needed)
    /// * `sample_rate` - Sample rate of `pcm_data`
    /// * `chunk_length` - Chunk length in seconds
    pub fn new(pcm_data: Vec<f32>, sample_rate: usize, chunk_length: usize) -> Result<Self> {
        let pcm_data = if sample_rate != SAMPLE_RATE {
            let mut resampler = MyResampler::new(sample_rate, SAMPLE_RATE);
            resampler.resample(&pcm_data)?
        } else {
            pcm_data
        };
        Ok(Self {
            pcm_data,
            chunk_samples: chunk_length * SAMPLE_RATE,
            position: 0,
        })
    }
}

impl PcmChunkProvider for InMemoryPcmSource {
    fn next_chunk(&mut self) -> Result<Option<Vec<f32>>> {
        if self.position >= self.pcm_data.len() {
            return Ok(None);
        }
        let end = (self.position + self.chunk_samples).min(self.pcm_data.len());
        let chunk = self.pcm_data[self.position..end].to_vec();
        self.position = end;
        Ok(Some(chunk))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn drain(source: &mut dyn PcmChunkProvider) -> Vec<Vec<f32>> {
        std::iter::from_fn(|| source.next_chunk().unwrap()).collect()
    }

    #[test]
    fn in_memory_chunks_are_contiguous() {
        let pcm: Vec<f32> = (0..(2 * SAMPLE_RATE + 123)).map(|i| i as f32).collect();
        let mut src = InMemoryPcmSource::new(pcm.clone(), SAMPLE_RATE, 1).unwrap();
        let chunks = drain(&mut src);
        assert_eq!(
            chunks.iter().map(Vec::len).collect::<Vec<_>>(),
            vec![SAMPLE_RATE, SAMPLE_RATE, 123]
        );
        assert_eq!(chunks.concat(), pcm);
    }

    #[test]
    fn in_memory_empty_has_no_chunk() {
        let mut src = InMemoryPcmSource::new(vec![], SAMPLE_RATE, 30).unwrap();
        assert!(src.next_chunk().unwrap().is_none());
    }

    fn decoded_total(chunk_sec: usize) -> (usize, usize) {
        let path = concat!(env!("CARGO_MANIFEST_DIR"), "/../samples/LJ025-0076.wav");
        let mut src =
            DecodedAudioSource::new_by_input(path.to_string(), chunk_sec as f64, 0).unwrap();
        let chunks = drain(&mut src);
        (chunks.len(), chunks.iter().map(Vec::len).sum())
    }

    #[test]
    fn decoded_audio_chunks_do_not_overlap() {
        // The sample is ~8.2s; 1s chunks must cover the same audio as a
        // single 30s chunk. Overlapping chunks would add about a codec packet
        // per chunk, far beyond the resampler's per-chunk rounding.
        let (n_small, small_total) = decoded_total(1);
        let (n_large, large_total) = decoded_total(30);
        assert_eq!(n_large, 1);
        assert_eq!(n_small, large_total.div_ceil(SAMPLE_RATE));
        let diff = small_total.abs_diff(large_total);
        assert!(
            diff <= 16 * n_small,
            "small={small_total} large={large_total}"
        );
    }
}
